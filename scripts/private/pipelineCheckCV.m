function run = pipelineCheckCV(mode, path, options, training, assignment)
options.CVMode = "both";
options.BaselineRun = path;
options.NestedRun = path;
run = demoCV(mode, options);
verifyDemoArtifacts(run, struct('OutputDirectory', ""), [], training, false);
settings = options.SyntheticCVOverrides;
settings.TrainingProfile = options.TrainingProfile;
expected = crossValidationConfig(settings);
if options.TrainingProfile == "general"
    assert(run.Config.AdaptivePCA && strcmp(run.Config.TrainingProfile,'general'), ...
        'genderRecognition:DemoArtifactMismatch','General pipeline needs adaptive default PCA.');
end
for field = ["Pipeline","Partition","Search","Benchmark"]
    assert(isequaln(run.Config.(field), jsondecode(jsonencode(expected.(field)))), ...
        'genderRecognition:DemoArtifactMismatch', 'Incompatible %s configuration in %s.', field, path);
end
required = ["predictions.mat","evaluation-summary.csv","fold-details.csv","method-summary.csv"];
assert(all(isfile(fullfile(path, required))), 'genderRecognition:DemoIncompleteRun', ...
    'Missing exported CV results in %s.', path);
assert(run.Partition.GroupBySubject && run.Partition.Stratified && ...
    all(run.Partition.SubjectOverlapCounts == 0) && isequal(run.Partition.SampleToFold(:), assignment(:)), ...
    'genderRecognition:DemoArtifactMismatch', 'Outer assignment differs in %s.', path);
for fold = 1:5
    records = run.Records([run.Records.FoldNumber] == fold);
    assert(isequal(sort([records.Method]), sort(run.Methods)) && ...
        all([records.NumEvaluationSamples] == nnz(assignment == fold)) && ...
        isequal(sort(run.Folds(fold).TrainIndices(:)), find(assignment ~= fold)) && ...
        isequal(sort(run.Folds(fold).ValidationIndices(:)), find(assignment == fold)), ...
        'genderRecognition:DemoArtifactMismatch', 'Invalid fold indices in %s.', path);
end
if mode == "nested"
    pages = demoSearchPages(run, options.Verbosity);
    assert(all(ismember(["Inner-fold candidate performance","Inner-fold selections"], [pages.Name])) && ...
        ~isempty(pages(end).Table), 'genderRecognition:InvalidRecommendation', ...
        'Missing or invalid nested search evidence in %s.', path);
end
end
