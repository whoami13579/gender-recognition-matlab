function run = run_independent_testing(trainingRunDirectory, testingPath, options)
%RUN_INDEPENDENT_TESTING Evaluate only pipelines reloaded from a verified bundle.
%   The default is the course profile. EvaluationMode also accepts "general"
%   and "retrospective". Every attempt is written to a new local directory.
arguments
    trainingRunDirectory (1,1) string
    testingPath (1,1) string = "test"
    options.EvaluationMode (1,1) string {mustBeMember(options.EvaluationMode, ["official", "general", "retrospective"])} = "official"
    options.GeneratePlots (1,1) logical = true
    options.OutputDirectory (1,1) string = ""
    options.Progress (1,1) function_handle = @(message) []
    options.ExpectedDatasetSHA256 (1,1) string = ""
    options.ExpectedManifestSHA256 (1,1) string = ""
end
writeLock = finalInternal.artifactWriteLock(); %#ok<NASGU>
trainingRunDirectory = finalInternal.resolvePath(trainingRunDirectory);
[pipelines, ~, frozen, training, trainingIndex, comparison] = finalInternal.readBundle(trainingRunDirectory);
manifestPath = fullfile(trainingRunDirectory, "model-manifest.json");
manifestSHA256 = finalInternal.checksum(manifestPath, true);
assert(options.ExpectedManifestSHA256 == "" || options.ExpectedManifestSHA256 == manifestSHA256, ...
    'genderRecognition:FrozenConfigurationMismatch', 'The frozen bundle changed after selection.');
verifiedUTC = finalInternal.utcNow();
[stage, scope, folder] = finalInternal.testScope(options.EvaluationMode, frozen.Synthetic);
destination = fullfile(trainingRunDirectory, folder);
if strlength(options.OutputDirectory) > 0
    destination = finalInternal.resolvePath(options.OutputDirectory);
end
[directory, staging] = finalInternal.newRun(destination, "attempt-");
metadata = struct('SchemaVersion', 2, 'Status', "incomplete", 'Synthetic', frozen.Synthetic, ...
    'OfficialEvaluation', false, 'EvaluationMode', options.EvaluationMode, ...
    'TrainingRevision', frozen.RepositoryRevision, ...
    'FrozenUTC', frozen.FrozenUTC, 'TrainingCompletedUTC', training.CompletedUTC, ...
    'BundleVerifiedUTC', verifiedUTC, 'TestingPath', testingPath, 'DatasetLoadedUTC', "", ...
    'TimingUnits', "seconds", 'MATLABVersion', string(version), 'ThreadLimit', maxNumCompThreads, ...
    'TrainingConfigurationSHA256', frozen.ConfigurationSHA256, 'Benchmark', training.Benchmark, ...
    'TrainingDatasetSHA256', frozen.TrainingDecodedSHA256, 'SelectionProvenance', frozen.SelectionProvenance, ...
    'ModelManifestSHA256', manifestSHA256, 'Methods', [pipelines.Method], ...
    'DatasetSHA256', "", 'CompletedMethods', 0, 'BatchSize', [], 'Reason', "", 'ErrorID', "");
metadata.TrainingProfile = finalInternal.recordedProfile(frozen);
if isfield(frozen,'TrainingStats')
    metadata.TrainingStats = frozen.TrainingStats;
end
if metadata.TrainingProfile == "general"
    metadata.SchemaVersion = 3;
end
run = struct('OutputDirectory', staging, 'Status', "incomplete", 'Synthetic', frozen.Synthetic, 'Records', struct([]));
try
    metadata.DatasetLoadStartedUTC = finalInternal.utcNow();
    options.Progress("Validating testing images and checking training overlap");
    [integrity, images, samples, imageHashes] = ...
        finalInternal.inspectTestingDataset(testingPath, training, trainingIndex, frozen.Synthetic);
    metadata.TestingPath = integrity.TestingPath;
    if isfield(integrity, 'DecodedSHA256') && integrity.DecodedSHA256 ~= ""
        metadata.DatasetLoadedUTC = finalInternal.utcNow();
    end
    metadata.BatchSize = integrity.NumImages;
    metadata.Reason = integrity.Reason;
    metadata.ErrorID = integrity.ErrorID;
    finalInternal.writeJSON(fullfile(staging, "dataset-integrity.json"), integrity);
    if integrity.Status == "passed"
        metadata.DatasetSHA256 = integrity.DecodedSHA256;
        assert(options.ExpectedDatasetSHA256 == "" || options.ExpectedDatasetSHA256 == metadata.DatasetSHA256, ...
            'genderRecognition:TestingDatasetChanged', 'The testing dataset changed after selection.');
        profile = folder;
        if options.EvaluationMode == "official"
            assert(frozen.Synthetic || integrity.OfficialEligible, ...
                'genderRecognition:UnexpectedDatasetProfile','%s',integrity.OfficialEligibilityReason);
            profile = "testing";
        end
        finalInternal.checkDatasetProfile(integrity, profile, frozen.Synthetic);
        initialRNG = rng;
        results = cell(1, numel(pipelines));
        samplePredictions = cell(1, numel(pipelines));
        for k = 1:numel(pipelines)
            pipeline = pipelines(k);
            options.Progress(sprintf('%s | model %d/%d (%s)', scope, k, numel(pipelines), pipeline.Method));
            [yPred, scores, inference] = benchmarkPipelineInference(pipeline, images, training.Benchmark);
            metrics = evaluateClassification(samples.Label, yPred, scores);
            timings = training.Results(k).Timing;
            timings.ClassifierInference = inference.ClassifierInference;
            timings.PipelineInference = inference.PipelineInference;
            context = struct('Method', pipeline.Method, 'EvaluationStage', stage);
            results{k} = buildEvaluationResult(context, metrics, pipeline.Preprocessor, ...
                pipeline.Projection, pipeline.Classifier, timings);
            samplePredictions{k} = struct('Method', pipeline.Method, 'Labels', samples.Label, ...
                'Predictions', yPred, 'Scores', scores);
            metadata.CompletedMethods = k;
        end
        assert(isequal(initialRNG, rng), 'genderRecognition:FinalRNGChanged', ...
            'Independent testing changed the global RNG.');
        options.Progress("Saving metrics, benchmark measurements, and individual predictions");
        records = [results{:}];
        predictions = [samplePredictions{:}];
        exportEvaluationResults(records, staging);
        save(fullfile(staging, "predictions.mat"), 'predictions', 'samples', 'imageHashes', '-v7');
        predictionTable = testingPredictionTable(predictions, samples.Filename);
        writetable(predictionTable, fullfile(staging, "individual-predictions.csv"));
        finalInternal.writeJSON(fullfile(staging, "cv-comparison.json"), comparison);
        metadata.ArtifactSHA256 = struct( ...
            'Results', finalInternal.checksum(fullfile(staging, "evaluation-results.json"), true), ...
            'Predictions', finalInternal.checksum(fullfile(staging, "predictions.mat"), true), ...
            'Integrity', finalInternal.checksum(fullfile(staging, "dataset-integrity.json"), true), ...
            'CVComparison', finalInternal.checksum(fullfile(staging, "cv-comparison.json"), true));
        if options.GeneratePlots
            plotIndependentTestFigures(records, comparison, fullfile(staging, "figures"), frozen.Synthetic, metadata);
        end
        metadata.EvaluationSourceSHA256 = pipelineSource();
        metadata.Status = "complete";
        metadata.OfficialEvaluation = options.EvaluationMode == "official" && integrity.OfficialEligible;
        run.Records = records;
    else
        metadata.Status = integrity.Status;
    end
catch cause
    metadata.ErrorID = string(cause.identifier);
    metadata.Reason = string(cause.message);
end
metadata.CompletedUTC = finalInternal.utcNow();
finalInternal.writeJSON(fullfile(staging, "test-metadata.json"), metadata);
if metadata.Status ~= "incomplete"
    finalInternal.moveArtifact(staging, directory);
    run.OutputDirectory = directory;
end
run.Status = metadata.Status;
run.Reason = metadata.Reason;
run.ErrorID = metadata.ErrorID;
fprintf('%s: %s. Local attempt: %s\n', scope, run.Status, run.OutputDirectory);
end
