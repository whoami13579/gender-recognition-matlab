function run = demoCV(mode, options)
run = struct('OutputDirectory', "");
if options.CVMode ~= "both" && options.CVMode ~= mode
    return
end
selector = "BaselineRun";
if mode == "nested"
    selector = "NestedRun";
end
parents = [fullfile("results", "cross-validation", mode), ...
    fullfile(options.OutputDirectory, "cross-validation", mode)];
[saved, directory] = demoSavedRun(options.(selector), parents, ...
    "run-*", "experiment-metadata.json", mode + " cross-validation", selector, ...
    @(path) loadCompatible(path, mode, options.TrainingProfile));
if ~isempty(saved)
    run = saved;
    run.OutputDirectory = directory;
end
end

function run = loadCompatible(path, mode, profile)
run = loadCrossValidationRun(path);
methods = ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp"];
assert(run.Status == "complete", 'genderRecognition:DemoIncompleteRun', ...
    'The saved %s experiment is incomplete (%s).', mode, path);
assert(string(run.Config.Mode) == mode && ...
    isequal(run.Methods, methods) && numel(run.Folds) == 5 && ...
    all([run.Records.EvaluationStage] == "cross-validation"), ...
    'genderRecognition:DemoIncompatibleRun', 'Expected completed four-method five-fold %s CV.', mode);
assert(isfield(run.Metadata, 'Dataset') && isstruct(run.Metadata.Dataset) && ...
    isfield(run.Metadata.Dataset, 'MatchesExpectedProfile'), ...
    'genderRecognition:DemoProvenanceUnavailable', 'The %s CV metadata lacks its dataset scope (%s).', mode, path);
assert(finalInternal.recordedProfile(run.Metadata.Dataset) == profile, ...
    'genderRecognition:DemoDataScope', ...
    'The %s CV dataset profile differs from the selected demonstration scope (%s).', mode, path);
run.Context = "Course-profile training | " + mode + " CV";
if profile == "general"
    run.Context = "General real training | " + mode + " CV";
elseif profile == "synthetic"
    run.Context = "Synthetic fixture | " + mode + " CV";
end
end
