function [catalog, training, testing] = demoCatalog(options, pinned, cache, final)
% Verify each changed local artifact once per menu session.
if nargin > 3
    catalog = independentAttempts(options, pinned(4), cache, final);
    return
end
training = cached(cache, "training", options.TrainingPath, "*", @() loadTraining(options));
testing = testingAvailability(options);
output = options.OutputDirectory;
catalog = cell(1, 3);
for stage = 1:3
    if stage < 3
        modes = ["baseline", "nested"];
        mode = modes(stage);
        relative = fullfile("cross-validation", mode);
        files = ["experiment-*.json", "folds.json", "evaluation-results.json", ...
            "configuration-recommendations.json", "hyperparameter-search.json"];
    else
        relative = "final-evaluation";
        files = ["*.json", "training-content-index.mat", fullfile("models", "*.mat")];
    end
    parents = fullfile(output, relative);
    if options.DiscoverDefaultRuns
        parents = [parents, finalInternal.resolvePath(fullfile("results", relative)), ...
            finalInternal.resolvePath(fullfile("results", "demo", relative))];
    end
    paths = demoRunPaths(pinned(stage), parents, "run-*");
    rows = repmat(emptyEntry(), 1, numel(paths));
    for k = 1:numel(paths)
        path = paths(k);
        dependencies = "";
        if ~isempty(training.Value)
            dependencies = training.Value.Digest;
        end
        key = "stage" + stage + "|" + path + "|" + dependencies;
        rows(k) = cached(cache, key, path, files, @() loadStage(stage, path, options, training.Value));
    end
    catalog{stage} = rows;
end
end

function paths = demoRunPaths(explicit, parents, pattern)
paths = explicit;
if strlength(explicit) > 0
    return
end
paths = strings(1, 0);
for parent = unique(parents, 'stable')
    entries = dir(fullfile(parent, pattern));
    for entry = entries([entries.isdir]).'
        paths(end + 1) = finalInternal.resolvePath(fullfile(entry.folder, entry.name)); %#ok<AGROW>
    end
end
paths = unique(paths, 'stable');
end

function entry = emptyEntry()
entry = struct('Path', "", 'State', "Missing", 'Value', [], 'Detail', "", 'Stamp', "");
end

function entry = cached(cache, key, path, patterns, loader)
signature = strings(0, 1);
present = isfolder(path);
if present
    for pattern = patterns
        files = dir(fullfile(path, pattern));
        for file = files(~ismember({files.name}, {'.', '..'})).'
            signature(end + 1, 1) = string(file.name) + "|" + file.bytes + ...
                "|" + compose("%.17g", file.datenum); %#ok<AGROW>
        end
    end
end
stamp = strjoin([string(present); sort(signature)], newline);
if isKey(cache, key) && cache(key).Stamp == stamp
    entry = cache(key);
    return
end
entry = emptyEntry();
entry.Path = path;
entry.Stamp = stamp;
if present
    if endsWith(path, ".incomplete")
        entry.State = "Incomplete";
        entry.Detail = "The export has not been committed.";
    else
        try
            [entry.Value, entry.Detail] = loader();
            entry.State = "Verified";
        catch cause
            entry.State = "Invalid";
            if any(string(cause.identifier) == ["genderRecognition:DemoArtifactMismatch", ...
                    "genderRecognition:DemoDataScope"])
                entry.State = "Incompatible";
            elseif strcmp(cause.identifier, 'genderRecognition:DemoIncompleteRun')
                entry.State = "Incomplete";
            end
            entry.Detail = string(cause.message) + " [" + cause.identifier + "]";
        end
    end
elseif isfile(path)
    entry.State = "Invalid";
    entry.Detail = "Expected a directory.";
end
cache(key) = entry;
end

function [identity, detail] = loadTraining(options)
assert(~any(strcmpi(split(replace(options.TrainingPath, "\", "/"), "/"), "test")), ...
    'genderRecognition:IndependentTestPath', 'The training path is reserved for independent testing.');
[~, ~, report] = finalInternal.loadImages(options.TrainingPath);
finalInternal.checkDatasetProfile(report, "training", options.Synthetic);
identity = struct('Name', "configured training dataset", 'Path', options.TrainingPath, ...
    'Digest', report.DecodedSHA256, 'SampleCount', report.NumImages, 'Synthetic', options.Synthetic);
detail = "Available (" + report.NumImages + " images)";
end

function [value, detail] = loadStage(stage, path, options, training)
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
    detail = "verified 4/4 | source commit " + info.Revision + " | " + info.CompletedUTC;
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
detail = "completed | source commit " + value.Metadata.RepositoryCommit + ...
    " | " + value.Metadata.TimestampUTC;
end

function rows = independentAttempts(options, explicit, cache, final)
parents = [fullfile(final.Path, "independent-test"), fullfile(options.OutputDirectory, "independent-test")];
if options.DiscoverDefaultRuns
    parents(end+1) = finalInternal.resolvePath("results/demo/independent-test");
end
paths = demoRunPaths(explicit, parents, "attempt-*");
rows = repmat(emptyEntry(), 1, numel(paths));
for k = 1:numel(paths)
    path = paths(k);
    key = "attempt|" + path + "|" + final.Value.Info.ManifestSHA256;
    rows(k) = cached(cache, key, path, ["test-metadata.json", "evaluation-results.json"], ...
        @() loadAttempt(path, final.Value.Info));
end
end

function [metadata, detail] = loadAttempt(path, info)
[metadata, ~] = demoTestAttempt(path, info);
detail = string(metadata.Status) + " | source commit " + string(metadata.TrainingRevision) + ...
    " | " + string(metadata.CompletedUTC) + " | dataset " + string(metadata.TestingPath);
end

function status = testingAvailability(options)
% A filename inventory is safe before a model is frozen. Pixels are untouched.
status = "Unavailable";
if isfile(options.TestingPath)
    status = "Invalid (expected a directory)";
elseif isfolder(options.TestingPath)
    files = dir(fullfile(options.TestingPath, '*'));
    files = files(~ismember({files.name}, {'.', '..'}));
    try
        assert(~isempty(files) && ~any([files.isdir]), 'Expected a flat, nonempty PNG directory.');
        labels = arrayfun(@(file) parseImageFilename(file.name), files);
        assert(any(labels == 0) && any(labels == 1) && ...
            (options.Synthetic || isequal([nnz(labels == 0), nnz(labels == 1)], [50, 50])), ...
            'The image inventory differs from the expected test profile.');
        status = "Available (" + numel(files) + " files, not verified)";
    catch cause
        status = "Invalid (" + cause.message + ")";
    end
end
end
