function results = run_cross_validation(trainingPath, overrides, progress, options)
%RUN_CROSS_VALIDATION Run a baseline or nested experiment using training PNGs.
arguments
    trainingPath = []
    overrides = struct()
    progress (1,1) function_handle = @(message) []
    options.TrainingProfile (1,1) string = ""
    options.Synthetic (1,1) logical
end
if options.TrainingProfile ~= "" || isfield(options,'Synthetic')
    options = finalInternal.trainingOptions(options);
    assert(~isfield(overrides,'TrainingProfile') || strcmpi(overrides.TrainingProfile,options.TrainingProfile), ...
        'genderRecognition:DemoDataScope','Conflicting training profiles.');
    overrides.TrainingProfile = options.TrainingProfile;
end
root = fileparts(fileparts(mfilename('fullpath')));
config = crossValidationConfig(overrides);
if ~isequal(trainingPath, [])
    config.TrainingPath = trainingPath;
    config = crossValidationConfig(config);
end
trainingPath = finalInternal.resolveTrainingPath(config.TrainingPath);
assert(isfolder(trainingPath), 'genderRecognition:InvalidDatasetPath', ...
    'Training data folder missing. Check TrainingPath (%s).', trainingPath);
config.TrainingPath = trainingPath;
started = tic;
metadata = describeRun(root);
[images, index, report] = finalInternal.loadImages(trainingPath);
[report,assignment] = finalInternal.validateTraining(report,index,config);
if config.TrainingProfile == "general"
    report = finalInternal.trainingDiagnostics(report,images,index,assignment);
end
report.RepositoryTrainingPath = strcmp(trainingPath,fullfile(root,'train'));
metadata.Dataset = report;
metadata.ExperimentSchemaVersion = 2;
y = index.Labels;
subjects = index.Subjects;
results = crossValidatePipelines(images, y, subjects, config, progress);
if config.TrainingProfile == "general"
    if ~isempty(results.Failures)
        issue = results.Failures(1);
        error('genderRecognition:InfeasibleTraining','%s outer fold %d: %s',issue.Method,issue.FoldNumber,issue.Reason);
    end
    assert(results.Status == "complete" && (isempty(results.FinalSearch) || results.FinalSearch.Status == "complete"), ...
        'genderRecognition:InfeasibleTraining','No eligible configuration for every method. Check rank and class means.');
end
metadata.Status = results.Status;
metadata.ExpectedRecords = numel(results.Methods) * numel(results.Folds);
metadata.CompletedRecords = numel(results.Records);
metadata.SearchSeconds = results.SearchSeconds;
metadata.FinalSelectionSeconds = [];
metadata.FinalSelectionStatus = "not-run";
if ~isempty(results.FinalSearch)
    metadata.FinalSelectionSeconds = results.FinalSearch.Seconds;
    metadata.FinalSelectionStatus = results.FinalSearch.Status;
end
metadata.ElapsedSecondsBeforeExport = toc(started);
results.Metadata = metadata;
[results.Summary, results.MeanROC] = summarizeCrossValidation(results.Records, results.Methods, numel(results.Folds));
results.OutputDirectory = "";
if config.ExportResults || config.GeneratePlots
    results.OutputDirectory = saveCrossValidationRun(results);
end
fprintf('%s: %s (%d/%d method-fold records).\n', config.Mode, results.Status, ...
    metadata.CompletedRecords, metadata.ExpectedRecords);
if strlength(results.OutputDirectory) > 0
    fprintf('Saved locally to %s\n', results.OutputDirectory);
end
end

function metadata = describeRun(root)
[status, revision] = system(sprintf('git -C "%s" rev-parse HEAD', root));
if status ~= 0
    revision = 'unavailable';
end
[status, tree] = system(sprintf('git -C "%s" status --porcelain --untracked-files=no', root));
processor = string(getenv('PROCESSOR_IDENTIFIER'));
if ispc
    processor = string(winqueryreg('HKEY_LOCAL_MACHINE', ...
        'HARDWARE\DESCRIPTION\System\CentralProcessor\0', 'ProcessorNameString'));
end
metadata = struct('ExperimentSchemaVersion', 1, 'TimestampUTC', string(datetime('now', ...
    'TimeZone', 'UTC', 'Format', "yyyy-MM-dd'T'HH:mm:ss'Z'")), ...
    'RepositoryCommit', string(strtrim(revision)), 'TrackedTreeClean', status == 0 && isempty(strtrim(tree)), ...
    'MATLABVersion', string(version), 'MATLABRelease', string(version('-release')), ...
    'OperatingSystem', string(system_dependent('getos')), 'Architecture', string(computer), ...
    'Processor', strtrim(processor), 'ThreadLimit', maxNumCompThreads, ...
    'ExecutionOrder', "Serial ascending folds, fixed method list cyclically rotated by fold; " + ...
    "complete fit before training stages; complete inference before inference stages.");
end
