function results = loadCrossValidationRun(directory)
%LOADCROSSVALIDATIONRUN Rebuild summaries and plot inputs without fitting models.
directory = strip(string(directory));
if endsWith(strip(replace(directory, "\", "/"), 'right', '/'), ".incomplete")
    error('genderRecognition:CVReloadFailed', 'The directory contains an uncommitted export.');
end
metadata = readJSON(directory, 'experiment-metadata.json');
if ~ismember(metadata.ExperimentSchemaVersion,[1 2]) || ~metadata.ResultsExported
    error('genderRecognition:CVReloadFailed', 'Expected a supported run directory with exported results.');
end
config = readJSON(directory, 'experiment-config.json');
foldData = readJSON(directory, 'folds.json');
if metadata.ExperimentSchemaVersion == 2
    data = metadata.Dataset;
    if strcmp(config.TrainingProfile,'general')
        assert(~data.MaterialDefect && data.ConflictingLabelPairs == 0 && ...
            data.CrossOuterFoldDuplicatePairs == 0 && numel(foldData.Folds) == 5, ...
            'genderRecognition:InvalidRecommendation','General training integrity checks failed.');
        files = ["configuration-recommendations","experiment-config","folds","hyperparameter-search"];
        keys = ["RecommendationSHA256","ConfigSHA256","FoldsSHA256","SearchSHA256"];
        for k = 1:(3 + strcmp(config.Mode,'nested'))
            path = fullfile(directory,files(k)+".json");
            assert(isfile(path) && strcmp(metadata.(keys(k)),finalInternal.checksum(path,true)), ...
                'genderRecognition:InvalidRecommendation','Changed %s. Rerun matching General CV.',files(k));
        end
    end
    assert(finalInternal.recordedProfile(data) == string(config.TrainingProfile) && ...
        (~strcmp(config.TrainingProfile,'official') || data.MatchesExpectedProfile) && ...
        (~data.MatchesExpectedProfile || isequal(data.ClassCounts(:),[100;100])) && ...
        sum(data.ClassCounts) == data.NumImages && numel(foldData.Partition.SampleToFold) == data.NumImages, ...
        'genderRecognition:DemoDataScope','CV training profile or sample counts disagree.');
end
methods = reshape(string(metadata.Methods), 1, []);
records = struct([]);
if metadata.CompletedRecords > 0
    records = loadEvaluationResults(fullfile(directory, 'evaluation-results.json'));
end
[summary, curves] = summarizeCrossValidation(records, methods, numel(foldData.Folds));
status = string(metadata.Status);
if numel(records) ~= metadata.CompletedRecords || ...
        numel(methods) * numel(foldData.Folds) ~= metadata.ExpectedRecords || ...
        string(metadata.Mode) ~= string(config.Mode) || ~any(status == ["complete", "incomplete"]) || ...
        (status == "complete" && any(summary.ValidAUCFolds ~= summary.ExpectedFolds))
    error('genderRecognition:CVReloadFailed', 'The manifest and evaluation records disagree.');
end
results = struct('Config', config, 'Metadata', metadata, 'Status', status, ...
    'Methods', methods, 'Folds', foldData.Folds, 'Partition', foldData.Partition, ...
    'Records', records, 'Summary', summary, 'MeanROC', curves, 'OutputDirectory', directory);
end

function value = readJSON(directory, name)
value = jsondecode(fileread(fullfile(directory, name)));
end
