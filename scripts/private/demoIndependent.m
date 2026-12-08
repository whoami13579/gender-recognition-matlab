function result = demoIndependent(bundle, options, evaluate, discover, source)
if nargin < 4
    discover = true;
end
if nargin < 5
    source = "saved";
end
explicit = strlength(options.IndependentAttempt) > 0;
requested = "";
if ~explicit && strlength(options.TestingPath) > 0
    requested = finalInternal.resolvePath(options.TestingPath);
end
directory = "";
metadata = [];
if explicit || (discover && ~options.ForceEvaluation)
    [directory, metadata] = selectAttempt(bundle, options, requested, evaluate);
end
if ~isempty(metadata) && string(metadata.Status) == "complete"
    result = completed(directory, source, options.Verbosity);
    return
end

if explicit
    status = string(metadata.Status);
elseif evaluate
    [~, ~, folder] = finalInternal.testScope(options.EvaluationMode, bundle.Synthetic);
    destination = fullfile(finalInternal.resolvePath(options.OutputDirectory), folder);
    run = run_independent_testing(bundle.OutputDirectory, requested, ...
        OutputDirectory=destination, GeneratePlots=false, EvaluationMode=options.EvaluationMode, ...
        Progress=@(message) fprintf('%s\n', message));
    directory = run.OutputDirectory;
    if run.Status == "complete"
        result = completed(directory, "new", options.Verbosity);
        return
    end
    metadata = demoTestAttempt(directory, bundle);
    status = run.Status;
elseif bundle.TrainingIntegrityDefect
    status = "blocked";
else
    status = "ready";
    if ~isfolder(requested) && ~isfile(requested)
        status = "unavailable";
    end
end
if isempty(metadata)
    [~, context] = finalInternal.testScope(options.EvaluationMode, bundle.Synthetic);
else
    context = attemptContext(metadata);
end
result = struct('Context', context, 'Status', status, 'OutputDirectory', directory, 'Records', struct([]));
fprintf('\n%s | %s\n', context, status);
if ~isempty(metadata) && (options.Verbosity ~= "summary" || status ~= "unavailable")
    fprintf('Saved local attempt: %s | %s | %s\n', directory, metadata.Status, metadata.CompletedUTC);
    if string(metadata.Status) ~= "unavailable" && strlength(string(metadata.Reason)) > 0
        fprintf('%s\n', metadata.Reason);
    end
end
switch status
    case "unavailable"
        fprintf('%s dataset unavailable.\n', context);
        fprintf('Final models are trained and ready.\n');
        fprintf('Accuracy, ROC, AUC, and inference time remain pending.\n');
    case "ready"
        fprintf('Configured dataset path exists. Run the independent action to validate and evaluate it.\n');
    case "blocked"
        if bundle.TrainingIntegrityDefect
            fprintf('The training audit recorded a material integrity defect.\n');
        end
end
end

function [directory, metadata] = selectAttempt(bundle, options, requested, evaluate)
directory = "";
metadata = [];
if strlength(options.IndependentAttempt) > 0
    directory = finalInternal.resolvePath(options.IndependentAttempt);
    assert(isfile(fullfile(directory, 'test-metadata.json')), 'genderRecognition:DemoMissingArtifact', ...
        'IndependentAttempt must point to a local attempt with test-metadata.json.');
    metadata = demoTestAttempt(directory, bundle);
    return
end

output = finalInternal.resolvePath(options.OutputDirectory);
[~, ~, folder] = finalInternal.testScope(options.EvaluationMode, bundle.Synthetic);
parents = unique([fullfile(bundle.OutputDirectory, folder), fullfile(output, folder)]);
complete = struct('Path', {}, 'Metadata', {});
unavailable = strings(0, 1);
other = strings(0, 1);
for parent = parents
    entries = dir(fullfile(parent, 'attempt-*', 'test-metadata.json'));
    for entry = entries.'
        if endsWith(entry.folder, ".incomplete")
            continue
        end
        try
            candidate = demoTestAttempt(entry.folder, bundle);
        catch cause
            if strcmp(cause.identifier, 'genderRecognition:DemoIndependentMismatch')
                continue
            end
            [~, name] = fileparts(entry.folder);
            fprintf('Skipping invalid independent attempt %s (%s).\n', name, cause.identifier);
            continue
        end
        stored = recordedTestingPath(candidate);
        if string(candidate.EvaluationMode) ~= options.EvaluationMode
            continue
        end
        if string(candidate.Status) == "complete"
            if sameTestingPath(stored, requested)
                complete(end + 1) = struct('Path', string(entry.folder), 'Metadata', candidate); %#ok<AGROW>
            else
                if strlength(stored) == 0
                    stored = "(testing path not recorded)";
                end
                other(end + 1, 1) = string(entry.folder) + " evaluated " + stored; %#ok<AGROW>
            end
        elseif string(candidate.Status) == "unavailable" && sameTestingPath(stored, requested)
            unavailable(end + 1, 1) = string(entry.folder); %#ok<AGROW>
        end
    end
end
if isempty(complete) && ~isempty(other)
    error('genderRecognition:DemoTestingPathMismatch', ...
        ['No completed attempt for the configured TestingPath (%s). ' ...
        'The frozen bundle has these completed attempts:\n%s\n' ...
        'Set IndependentAttempt to display a saved evaluation, or call ' ...
        'run_independent_testing directly to deliberately evaluate the requested dataset.'], ...
        requested, strjoin(other, newline));
end
if evaluate && ~isempty(complete)
    audit = demoTestingAudit(bundle, requested);
    % demoTestAttempt already verified the model checksum when it was recorded.
    matches = arrayfun(@(entry) isfield(entry.Metadata, 'ModelManifestSHA256') && ...
        matchesTestingDataset(entry.Metadata, entry.Path, audit), complete);
    complete = complete(matches);
    if isempty(complete)
        fprintf('No saved attempt matches the current testing dataset and frozen model manifest.\n');
    end
end
if numel(complete) > 1
    error('genderRecognition:DemoAmbiguousRun', ...
        ['Multiple compatible completed independent attempts were found. ' ...
        'Set IndependentAttempt to one of:\n%s'], strjoin([complete.Path], newline));
elseif isscalar(complete)
    directory = complete.Path;
    metadata = complete.Metadata;
elseif isscalar(unavailable)
    directory = unavailable(1);
    metadata = demoTestAttempt(directory, bundle);
end
end

function path = recordedTestingPath(metadata)
path = "";
if isfield(metadata, 'TestingPath') && ischar(metadata.TestingPath) && isrow(metadata.TestingPath)
    path = string(metadata.TestingPath);
end
end

function same = sameTestingPath(stored, requested)
same = false;
if strlength(stored) == 0
    return
end
try
    stored = finalInternal.resolvePath(stored);
catch
    % An inaccessible or invalid recorded directory requires explicit selection.
    return
end
same = stored == requested || (ispc && strcmpi(stored, requested));
end

function context = attemptContext(metadata)
[~, context] = finalInternal.testScope(string(metadata.EvaluationMode), metadata.Synthetic);
end

function result = completed(directory, source, verbosity)
[records, metadata, dataset] = loadIndependentTestRun(directory);
context = attemptContext(metadata);
testingPath = recordedTestingPath(metadata);
assert(strlength(testingPath) > 0, 'genderRecognition:DemoProvenanceUnavailable', ...
    'The selected completed attempt has no recorded testing directory (%s).', directory);
description = "Loaded saved independent evaluation";
if source == "new"
    description = "Newly evaluated independent results";
end
summary = demoPresentation.independentSummary(records);
if verbosity == "summary"
    fprintf('%s | %s | %d evaluated images\n', context, description, metadata.BatchSize);
    auc = compose("%.3f", summary.AUC);
    auc(isnan(summary.AUC)) = "N/A (requires both classes)";
    fprintf('%s\n', strjoin(summary.Method + " " + compose("%.2f%%", summary.AccuracyPct) + ...
        " / AUC " + auc, " | "));
else
    fprintf('\n%s | %s | complete | %s | frozen revision %s\nLocal attempt: %s\nEvaluated testing directory: %s\n', ...
        context, description, metadata.CompletedUTC, metadata.TrainingRevision, directory, testingPath);
    fprintf('In-memory inference medians in ms for a batch of %d images.\n', metadata.BatchSize);
    disp(summary);
    fprintf('Confusion matrices use actual labels on rows and predicted labels on columns [0, 1].\n');
    for record = records(:).'
        fprintf('%s\n', record.Method);
        disp(record.ConfusionMatrix);
    end
    if verbosity == "debug"
        disp(metadata);
    end
end
result = struct('Context', context, 'Status', "complete", 'OutputDirectory', directory, ...
    'Records', records, 'Summary', summary, 'Source', source, 'TestingPath', testingPath, ...
    'TrainingRevision', string(metadata.TrainingRevision), 'CompletedUTC', string(metadata.CompletedUTC), ...
    'NumEvaluationSamples', metadata.BatchSize, 'OfficialEvaluation', metadata.OfficialEvaluation, ...
    'Metadata', metadata, 'Dataset', dataset);
end
