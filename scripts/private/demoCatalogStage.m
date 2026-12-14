function [value, detail] = demoCatalogStage(stage, path, options, training)
empty = struct('OutputDirectory', "");
options.CVMode = "both";
if stage == 1
    options.BaselineRun = path;
    value = demoCV("baseline", options);
    verifyDemoArtifacts(value, empty, [], training, false);
elseif stage == 2
    options.NestedRun = path;
    value = demoCV("nested", options);
    verifyDemoArtifacts(empty, value, [], training, false);
else
    options.FinalRun = path;
    [info, pipelines] = demoModels(options);
    verifyDemoArtifacts(empty, empty, info, training, false);
    value = struct('Info', info, 'Pipelines', pipelines);
    detail = options.TrainingProfile + " | verified " + numel(pipelines) + "/" + numel(pipelineMethods()) + ...
        " | source commit " + info.Revision + " | " + info.CompletedUTC;
    return
end
partition = value.Partition;
assignment = partition.SampleToFold(:);
assert(partition.NumFolds == 5 && partition.GroupBySubject && partition.Stratified && ...
    numel(partition.SubjectOverlapCounts) == 5 && all(partition.SubjectOverlapCounts == 0) && ...
    isequal(unique(assignment).', 1:5), ...
    'genderRecognition:DemoArtifactMismatch', 'Invalid five-fold partition provenance (%s).', path);
for fold = 1:5
    records = value.Records([value.Records.FoldNumber] == fold);
    assert(isequal(sort(value.Folds(fold).ValidationIndices(:)), find(assignment == fold)) && ...
        isequal(sort(value.Folds(fold).TrainIndices(:)), find(assignment ~= fold)) && ...
        numel(records) == numel(value.Methods) && all([records.NumEvaluationSamples] == nnz(assignment == fold)), ...
        'genderRecognition:DemoArtifactMismatch', 'Saved fold indices disagree with the partition (%s).', path);
end
detail = options.TrainingProfile + " | completed | source commit " + value.Metadata.RepositoryCommit + ...
    " | " + value.Metadata.TimestampUTC;
end
