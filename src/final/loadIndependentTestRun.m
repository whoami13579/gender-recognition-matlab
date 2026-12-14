function [records, metadata, dataset] = loadIndependentTestRun(directory)
%LOADINDEPENDENTTESTRUN Read verified records and optional saved sample details.
directory = finalInternal.resolvePath(directory);
assert(~endsWith(directory, ".incomplete"), 'genderRecognition:IncompleteIndependentTest', ...
    'The independent test export is incomplete.');
[metadata, stage] = finalInternal.readTestMetadata(directory);
assert(string(metadata.Status) == "complete", ...
    'genderRecognition:IncompleteIndependentTest', 'Expected a completed test attempt.');
isCurrent = metadata.SchemaVersion >= 2;
resultsPath = fullfile(directory, "evaluation-results.json");
integrityPath = fullfile(directory, "dataset-integrity.json");
predictionPath = fullfile(directory, "predictions.mat");
if isCurrent
    checkHash(resultsPath, metadata.ArtifactSHA256.Results);
    checkHash(integrityPath, metadata.ArtifactSHA256.Integrity);
    checkHash(predictionPath, metadata.ArtifactSHA256.Predictions);
    checkHash(fullfile(directory, "cv-comparison.json"), metadata.ArtifactSHA256.CVComparison);
    methods = reshape(string(metadata.Methods), 1, []);
else
    % The original format used this fixed method order and no sample manifest.
    methods = ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp"];
end
records = loadEvaluationResults(resultsPath);
assert(isequal([records.Method], methods) && numel(unique(methods)) == numel(methods) && ...
    all([records.EvaluationStage] == stage) && all([records.NumEvaluationSamples] == metadata.BatchSize) && ...
    metadata.CompletedMethods == numel(methods) && (~metadata.OfficialEvaluation || ...
    (metadata.BatchSize == 100 && all(arrayfun(@(r) isequal(sum(r.ConfusionMatrix, 2), [50; 50]), records)))), ...
    'genderRecognition:FinalArtifactInvalid', 'The test records disagree with their metadata.');
if isfield(metadata,'TrainingStats')
    assert(all([records.NumTrainingSamples] == metadata.TrainingStats.NumImages), ...
        'genderRecognition:FinalArtifactInvalid','Test records have inconsistent training counts.');
end
dataset = struct('Integrity', struct(), 'Predictions', struct([]), 'Samples', table(), 'ImageHashes', strings(0, 1));
if isfile(integrityPath)
    dataset.Integrity = jsondecode(fileread(integrityPath));
end
if isCurrent
    integrity = dataset.Integrity;
    assert(string(integrity.Status) == "passed" && integrity.NumImages == metadata.BatchSize && ...
        strlength(string(metadata.DatasetSHA256)) == 64 && strcmp(integrity.DecodedSHA256, metadata.DatasetSHA256) && ...
        string(integrity.TestingPath) == string(metadata.TestingPath) && ...
        (~metadata.OfficialEvaluation || integrity.OfficialEligible) && ...
        integrity.TrainingTestDuplicatePairs == 0 && integrity.ConflictingLabelPairs == 0 && ...
        all(arrayfun(@(r) isequal(sum(r.ConfusionMatrix, 2), integrity.ClassCounts(:)), records)), ...
        'genderRecognition:FinalArtifactInvalid', 'The testing integrity manifest disagrees with the saved results.');
end
if nargout < 3 || ~isfile(predictionPath)
    return
end
saved = load(predictionPath, '-mat');
predictions = saved.predictions;
assert(isequal(string({predictions.Method}), methods), ...
    'genderRecognition:FinalArtifactInvalid', 'Saved prediction methods disagree with the results.');
labels = predictions(1).Labels;
for k = 1:numel(records)
    row = predictions(k);
    score = row.Scores;
    predicted = row.Predictions;
    assert(isequal(row.Labels, labels) && isequal(size(score), [metadata.BatchSize 1]) && ...
        isequal(size(labels), size(score), size(predicted)) && ...
        all(isfinite(score)) && isequal(predicted, double(score > 0)), ...
        'genderRecognition:FinalArtifactInvalid', 'Saved predictions disagree with the frozen decision rule.');
    metrics = evaluateClassification(labels, predicted, score);
    assert(isequal(metrics.ConfusionMatrix, records(k).ConfusionMatrix) && ...
        isequal(metrics.ROC.FPR, records(k).ROC.FPR) && isequal(metrics.ROC.TPR, records(k).ROC.TPR), ...
        'genderRecognition:FinalArtifactInvalid', 'Saved predictions disagree with the evaluation metrics.');
end
dataset.Predictions = predictions;
if isCurrent
    samples = saved.samples;
    filenames = samples.Filename;
    assert(istable(samples) && isequal(samples.Label, labels) && ...
        numel(unique(lower(filenames))) == metadata.BatchSize && ...
        isequal(size(saved.imageHashes), size(labels)) && all(strlength(saved.imageHashes) == 64) && ...
        all(arrayfun(@(k) parseImageFilename(filenames(k)) == labels(k), (1:numel(labels)).')), ...
        'genderRecognition:FinalArtifactInvalid', 'Invalid saved sample manifest.');
    dataset.Samples = samples;
    dataset.ImageHashes = saved.imageHashes;
end
end

function checkHash(path, expected)
assert(isfile(path) && finalInternal.checksum(path, true) == string(expected), ...
    'genderRecognition:FinalArtifactInvalid', 'A testing artifact is missing or has a checksum mismatch (%s).', path);
end
