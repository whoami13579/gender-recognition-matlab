function demo = demoFullPipeline(options, execute)
% Each invocation owns its journal. Resume references previous immutable artifacts.
output = finalInternal.resolvePath(options.OutputDirectory);
for dataPath = [options.TrainingPath, options.TestingPath]
    if dataPath ~= ""
        assert(~resultPathsOverlap(output, finalInternal.resolvePath(dataPath)), ...
            'genderRecognition:UnsafeResultsPath', 'Pipeline output overlaps the dataset at %s.', dataPath);
    end
end
pipelineLock = finalInternal.artifactWriteLock("pipeline"); %#ok<NASGU>
history = pipelineHistory(output);
parent = fullfile(output, "full-pipeline");
[directory, staging] = finalInternal.newRun(parent, "run-");
finalInternal.moveArtifact(staging, directory);
manifestFile = fullfile(directory, "pipeline-manifest.json");
template = struct('Name', "", 'Status', "Pending", 'StartedUTC', "", 'EndedUTC', "", ...
    'Seconds', 0, 'Inputs', "", 'Path', "", 'Digest', "", 'Reason', "");
names = ["Dataset validation","Data preparation","Feature analysis","Baseline CV","Nested CV", ...
    "Final model training","Independent testing","Figure export","Complete demonstration"];
stages = repmat(template, 1, numel(names));
for k = 1:numel(names)
    stages(k).Name = names(k);
end
m = struct('SchemaVersion', 2, 'TrainingProfile', options.TrainingProfile, 'RunDirectory', directory, 'Mode', options.FullMode, ...
    'TrainingPath', options.TrainingPath, 'TestingPath', options.TestingPath, 'Key', "", ...
    'Status', "Running", 'FoldROC', options.FoldROC, 'Stages', stages);
pipelineWrite(fullfile(directory, "pipeline-config.json"), rmfield(options, {'MenuInput','ImagePicker','CancelRequested'}));
cleanup = onCleanup(@() closeInterrupted(manifestFile));
requested = [options.BaselineRun, options.NestedRun, options.FinalRun, options.IndependentAttempt];
options.OutputDirectory = output;
show = options.ShowFigures;
window = gobjects(0);
if show && usejava('desktop')
    window = waitbar(0, 'Starting experiment', 'Name', 'Full experiment pipeline', ...
        'CreateCancelBtn', @(button,~) delete(ancestor(button,'figure')));
    windowCleanup = onCleanup(@() delete(window(isgraphics(window)))); %#ok<NASGU>
end
options.ShowFigures = false;
options.CVMode = "both";
detailed = options.Verbosity ~= "summary";
prior = {};
testDigest = "";
demo = struct();
fprintf('Full Experiment Pipeline | %s | %s\n', options.FullMode, manifestFile);
for stage = 1:9
    started = tic;
    m.Stages(stage).Status = "Running";
    m.Stages(stage).StartedUTC = finalInternal.utcNow();
    pipelineWrite(manifestFile, m);
    try
        progress(sprintf('[%d/9] %s | Running', stage, names(stage)));
        path = "";
        reason = "No verified compatible artifact.";
        state = "Completed";
        inputs = "";
        if stage == 1
            settings = options.SyntheticCVOverrides;
            settings.TrainingProfile = options.TrainingProfile;
            config = crossValidationConfig(settings);
            [options.TrainingPath, options.TestingPath] = finalInternal.resolveTrainingPath( ...
                options.TrainingPath, options.TestingPath);
            assert(options.TestingPath == "" || ~resultPathsOverlap(options.TrainingPath, options.TestingPath), ...
                'genderRecognition:DemoDatasetOverlap', 'Training and testing directories must be separate.');
            assert(config.Search.RecommendFinal && config.Search.NumFolds == 4 && ...
                config.Search.RandomSeed == 42 && config.Partition.GroupBySubject, ...
                'genderRecognition:InvalidCVConfig', 'The full pipeline requires grouped CV and four-fold final selection (seed 42).');
            assert(all(requested == "") || options.FullMode == "reuse", ...
                'genderRecognition:PipelineSelection', 'Explicit artifact selectors require reuse mode.');
            [~, index, report] = finalInternal.loadImages(options.TrainingPath);
            report = finalInternal.validateTraining(report,index,config);
            identity = struct('Name', "configured training dataset", 'Path', options.TrainingPath, ...
                'Digest', report.DecodedSHA256, 'SampleCount', report.NumImages, 'TrainingProfile', options.TrainingProfile, 'Synthetic', options.Synthetic);
            [source, m.Revision] = pipelineSource();
            m.SourceDigest = source;
            m.Key = pipelineKey(options, identity, source);
            m.TrainingPath = options.TrainingPath;
            m.TestingPath = options.TestingPath;
            m.Dataset = identity;
            prior = matchingRuns(history, m);
            path = fullfile(directory, "dataset-validation.json");
            pipelineWrite(path, report);
            reason = "Verified current training data and path isolation.";
        else
            inputs = stageInputs(stage, m, options);
            if stage >= 4 && stage <= 7
                selector = requested(stage-3);
                if selector ~= ""
                    selector = finalInternal.resolvePath(selector);
                end
            else
                selector = "";
            end
            if stage < 9
                [path, reason] = reusable(prior, stage, inputs, selector);
            end
            if stage >= 4 && stage <= 7 && path == "" && options.FullMode == "reuse" && ...
                    (stage ~= 7 || testDigest ~= "absent")
                % Try standalone results only when their source and inputs can be verified.
                path = standalone(stage, selector);
                if path ~= ""
                    reason = "Verified standalone experiment.";
                end
            end
            if path ~= ""
                state = "Reused";
            elseif options.FullMode == "rebuild"
                reason = "Full rebuild requested.";
            end
            switch stage
                case 2
                    if path == ""
                        dataset = run_dataset_analysis(options.TrainingPath, config.Pipeline.Preprocessing, detailed);
                        [partition, assignment] = run_partition_analysis(options.TrainingPath, config.Partition, detailed);
                        path = fullfile(directory, "preparation.mat");
                        save(path, 'dataset', 'partition', 'assignment');
                    else
                        saved = load(path, 'assignment');
                        assignment = saved.assignment;
                    end
                case 3
                    if path == ""
                        path = fullfile(directory, "features");
                        [~, pca] = run_pca_analysis(options.TrainingPath, struct(), config.Pipeline.Preprocessing, [], false, detailed);
                        [~, lda] = run_lda_analysis(options.TrainingPath, struct(), config.Pipeline.Preprocessing, [], detailed);
                        for diagnostic = {pca, lda}
                            data = diagnostic{1};
                            assert(string(data.DatasetSHA256) == identity.Digest, ...
                                'genderRecognition:DemoArtifactMismatch', 'Training data changed during feature analysis.');
                            data.TrainingProfile = options.TrainingProfile;
                            if options.TrainingProfile == "general"
                                data.Scope = data.Scope + " | General real training";
                            elseif options.Synthetic
                                data.Scope = data.Scope + " | Synthetic fixture";
                            end
                            demoPresentation.diagnosticStore("save", path, data.Kind, data);
                        end
                    end
                case {4, 5}
                    mode = ["baseline","nested"];
                    mode = mode(stage-3);
                    if path == ""
                        result = execute(mode, options, @progress);
                        fields = ["Baseline","Nested"];
                        path = result.(fields(stage-3)).OutputDirectory;
                    end
                    cv = pipelineCheckCV(mode, path, options, identity, assignment);
                    if stage == 4
                        baseline = cv;
                        options.BaselineRun = path;
                    else
                        nested = cv;
                        options.NestedRun = path;
                        verifyDemoArtifacts(baseline, nested, [], identity, false);
                    end
                case 6
                    if path == ""
                        result = run_final_training(options.TrainingPath, TrainingProfile=options.TrainingProfile, ...
                            BaselineRun=options.BaselineRun, NestedRun=options.NestedRun, ...
                            RequireRecommendations=true, Benchmark=config.Benchmark, ...
                            OutputDirectory=fullfile(output, "final-evaluation"), Progress=@progress);
                        path = result.OutputDirectory;
                    end
                    [info, pipelines] = pipelineCheckFinal(path, options, baseline, nested, identity);
                    options.FinalRun = path;
                case 7
                    if ~isfolder(options.TestingPath) && ~isfile(options.TestingPath)
                        assert(selector == "", 'genderRecognition:PipelineSelection', 'Selected attempt has no configured test dataset.');
                        state = "Skipped";
                        reason = "Configured independent testing directory is absent.";
                    else
                        if path == ""
                            result = run_independent_testing(options.FinalRun, options.TestingPath, ...
                                OutputDirectory=fullfile(output, "independent-test"), GeneratePlots=false, ...
                                EvaluationMode="official", ExpectedDatasetSHA256=testDigest, ...
                                ExpectedManifestSHA256=info.ManifestSHA256, Progress=@progress);
                            path = result.OutputDirectory;
                            m.Stages(stage).Path = path;
                            if strcmp(result.ErrorID, 'genderRecognition:DemoCancelled')
                                error('genderRecognition:DemoCancelled', '%s', result.Reason);
                            end
                            assert(result.Status == "complete", 'genderRecognition:DemoIndependentFailed', ...
                                '%s [%s] at %s', result.Reason, result.ErrorID, path);
                        end
                        meta = demoTestAttempt(path, info);
                        audit = jsondecode(fileread(fullfile(path, 'dataset-integrity.json')));
                        assert(strcmp(meta.EvaluationMode, 'official') && strcmp(meta.Status, 'complete') && ...
                            strcmp(meta.TestingPath, options.TestingPath) && strcmp(audit.DecodedSHA256, testDigest), ...
                            'genderRecognition:DemoIndependentMismatch', 'Independent result does not match this evaluation.');
                    end
                    options.IndependentAttempt = path;
                case 8
                    if path == ""
                        path = pipelineFigures(options, m.Stages(2).Path, m.Stages(3).Path, baseline, nested, info, pipelines);
                    end
                case 9
                    options.ShowFigures = show;
                    demo = pipelinePresent(m, options, identity);
                    reason = "Verified and presented the selected experiment.";
            end
        end
        m.Stages(stage).Path = path;
        m.Stages(stage).Inputs = inputs;
        if path ~= ""
            m.Stages(stage).Digest = pipelineArtifactDigest(path);
        end
        m.Stages(stage).Status = state;
        m.Stages(stage).Reason = reason;
        if stage == 9
            m.Status = "Completed";
        end
    catch cause
        state = "Failed";
        if strcmp(cause.identifier, 'genderRecognition:DemoCancelled') || contains(lower(cause.identifier), 'operationterminated')
            state = "Cancelled";
        end
        m.Stages(stage).Status = state;
        m.Stages(stage).Reason = string(cause.message) + " [" + cause.identifier + "]";
        m.Status = state;
        finishStage();
        rethrow(cause);
    end
    finishStage();
end
demo.Manifest = m;
fprintf('Completed in %.1f s | %d reused stages | independent testing: %s\nManifest: %s\n', ...
    sum([m.Stages.Seconds]), nnz([m.Stages.Status] == "Reused"), m.Stages(7).Status, manifestFile);

    function progress(message)
        if ~isempty(window)
            drawnow;
            assert(isgraphics(window), 'genderRecognition:DemoCancelled', 'Operation cancelled.');
            waitbar((stage-1)/numel(names), window, message);
        end
        assert(~options.CancelRequested(), 'genderRecognition:DemoCancelled', 'Operation cancelled.');
        fprintf('%s\n', message);
    end

    function finishStage()
        m.Stages(stage).Seconds = toc(started);
        m.Stages(stage).EndedUTC = finalInternal.utcNow();
        if m.Status ~= "Running"
            pipelineWrite(fullfile(directory, "pipeline-summary.json"), ...
                struct('Status', m.Status, 'Manifest', manifestFile, 'Stages', m.Stages));
        end
        pipelineWrite(manifestFile, m);
        fprintf('[%d/9] %s | %s | %s\n', stage, names(stage), m.Stages(stage).Status, m.Stages(stage).Reason);
    end

    function inputs = stageInputs(k, journal, current)
        extra = "";
        if k == 4 || k == 5
            extra = finalInternal.checksum(assignment(:), false);
        elseif k == 6
            extra = current.TrainingPath;
        elseif k == 7
            testDigest = "absent";
            if isfolder(current.TestingPath) || isfile(current.TestingPath)
                [~, ~, test] = finalInternal.loadImages(current.TestingPath);
                finalInternal.checkDatasetProfile(test, "testing", current.Synthetic);
                testDigest = string(test.DecodedSHA256);
            end
            extra = [current.TestingPath, testDigest];
        elseif k == 8
            extra = string(current.FoldROC);
        end
        inputs = pipelineStageInputs(k, journal, extra);
    end

    function path = standalone(k, selector)
        path = "";
        if selector == "" && ~isfolder(output) && ~options.DiscoverDefaultRuns
            return
        end
        pinned = strings(1,4);
        pinned(k-3) = selector;
        cache = containers.Map('KeyType','char','ValueType','any');
        if k == 7
            model = struct('Path', options.FinalRun, 'Value', struct('Info', info));
            entries = demoCatalog(options, pinned, cache, model);
        else
            catalog = demoCatalog(options, pinned, cache);
            entries = catalog{k-3};
        end
        for entry = entries
            try
                assert(entry.State == "Verified", '%s', entry.Detail);
                claimed = any(cellfun(@(h) strcmp(h.Stages(k).Path, entry.Path), history));
                assert(~claimed, 'Already covered by an incompatible pipeline record.');
                if k == 7
                    meta = entry.Value;
                    assert(~endsWith(entry.Path, '.incomplete') && strcmp(meta.Status, 'complete') && ...
                        strcmp(meta.EvaluationMode, 'official') && strcmp(meta.TestingPath, options.TestingPath) && ...
                        isfield(meta, 'EvaluationSourceSHA256') && strcmp(meta.EvaluationSourceSHA256, m.SourceDigest), ...
                        'Different evaluation mode, testing path or evaluation code.');
                    audit = jsondecode(fileread(fullfile(entry.Path, 'dataset-integrity.json')));
                    assert(strcmp(audit.DecodedSHA256, testDigest) && audit.NumImages == meta.BatchSize && ...
                        audit.TrainingTestDuplicatePairs == 0 && audit.ConflictingLabelPairs == 0, ...
                        'Independent testing data or integrity checks differ.');
                    path = entry.Path;
                    return
                end
                if k < 6
                    modes = ["baseline","nested"];
                    cvRun = pipelineCheckCV(modes(k-3), entry.Path, options, identity, assignment);
                    revision = cvRun.Metadata.RepositoryCommit;
                    clean = cvRun.Metadata.TrackedTreeClean;
                else
                    model = pipelineCheckFinal(entry.Path, options, baseline, nested, identity);
                    data = jsondecode(fileread(fullfile(entry.Path, 'training-metadata.json')));
                    revision = model.Revision;
                    clean = data.TrackedTreeClean;
                    assert(isequaln(model.Benchmark, config.Benchmark));
                end
                assert(clean && ~isempty(regexp(char(revision), '^[0-9a-f]{40}$', 'once')), ...
                    'Original algorithm revision could not be verified.');
                sourcePaths = ["src/data", "src/validation", "src/features", "src/classifiers", ...
                    "src/pipelines", "src/evaluation", "scripts/run_cross_validation.m"];
                if k == 6
                    sourcePaths = [sourcePaths, "src/final", "scripts/run_final_training.m"];
                end
                sourcePaths = [sourcePaths, ":(exclude)src/evaluation/+demoPresentation/**", ...
                    ":(exclude)src/evaluation/plot*.m", ":(exclude)src/evaluation/private/saveCVFigure.m"];
                [ok, ~] = system(sprintf('git -C "%s" diff --quiet %s -- %s', finalInternal.root(), ...
                    revision, strjoin('"' + sourcePaths + '"', ' ')));
                assert(ok == 0, 'Source differs from recorded algorithm revision.');
                path = entry.Path;
                return
            catch cause
                fprintf('Skipping standalone artifact %s (%s).\n', entry.Path, cause.message);
            end
        end
        assert(selector == "", 'genderRecognition:PipelineSelection', 'Incompatible explicit artifact: %s', selector);
    end
end

function prior = matchingRuns(runs, m)
prior = {};
if m.Mode == "rebuild"
    return
end
for k = 1:numel(runs)
    candidate = runs{k};
    if ~strcmp(candidate.Key, m.Key)
        continue
    end
    if m.Mode == "resume"
        if ~strcmp(candidate.Status, 'Completed') && strcmp(candidate.TrainingPath, m.TrainingPath) && ...
                strcmp(candidate.TestingPath, m.TestingPath)
            prior = {candidate};
            return
        end
    else
        prior{end+1} = candidate; %#ok<AGROW>
    end
end
if m.Mode == "resume"
    error('genderRecognition:PipelineResume', 'No compatible incomplete pipeline. Use reuse or rebuild.');
end
end

function [path, reason] = reusable(prior, stage, inputs, selector)
path = "";
reason = "No compatible completed stage.";
for k = 1:numel(prior)
    record = prior{k}.Stages(stage);
    candidate = string(record.Path);
    if ~any(string(record.Status) == ["Completed","Reused"]) || ...
            ~strcmp(record.Inputs, inputs) || candidate == "" || (selector ~= "" && candidate ~= selector)
        continue
    end
    try
        assert(strcmp(pipelineArtifactDigest(candidate), record.Digest), 'Stored file checksum differs.');
        path = candidate;
        reason = "Verified stage from " + string(prior{k}.RunDirectory);
        return
    catch cause
        reason = "Invalid prior artifact: " + string(cause.message);
        fprintf('%s (%s)\n', reason, candidate);
    end
end
end

function closeInterrupted(file)
if ~isfile(file)
    return
end
m = jsondecode(fileread(file));
if strcmp(m.Status, 'Running')
    idx = find(strcmp({m.Stages.Status}, 'Running'), 1);
    if ~isempty(idx)
        m.Stages(idx).Status = 'Cancelled';
        m.Stages(idx).EndedUTC = finalInternal.utcNow();
        started = datetime(m.Stages(idx).StartedUTC, 'InputFormat', "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", 'TimeZone', 'UTC');
        m.Stages(idx).Seconds = max(0, seconds(datetime('now', 'TimeZone', 'UTC') - started));
        m.Stages(idx).Reason = 'Execution interrupted before publication.';
        m.Status = 'Cancelled';
        pipelineWrite(file, m);
        pipelineWrite(fullfile(fileparts(file), "pipeline-summary.json"), m);
    end
end
end
