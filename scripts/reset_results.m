function report = reset_results(action, options)
%RESET_RESULTS Inspect, archive, delete or restore saved experiment outputs.
%   Mutating operations require Confirmation ("ARCHIVE", "DELETE", "RESTORE")
%   or Interactive=true. With neither, the operation prints its plan only.
arguments
    action (1,1) string {mustBeMember(action, ["preview", "archive", "clean-incompatible", "delete", "restore"])} = "preview"
    options.TrainingPath (1,1) string = "train"
    options.TestingPath (1,1) string = "test"
    options.OutputDirectory (1,1) string = "results"
    options.Synthetic (1,1) logical
    options.TrainingProfile (1,1) string = ""
    options.Archive (1,1) string = ""
    options.Confirmation (1,1) string = ""
    options.Interactive (1,1) logical = false
    options.MenuInput (1,1) function_handle = @readConfirmation
    options.ShowFigures (1,1) logical = false
    options.Verbosity (1,1) string {mustBeMember(options.Verbosity, ["summary", "detailed", "debug"])} = "summary"
end
options = finalInternal.trainingOptions(options);
[root, archives, options] = resultRoots(options);
[runs, unknown] = resultInventory(root, action ~= "preview");
[runs, embedded] = resultCompatibility(root, runs, options);
backups = availableArchives(archives, root);
report = struct('OutputDirectory', root, 'ArchiveDirectory', archives, 'Runs', runs, 'EmbeddedAttempts', embedded, ...
    'Unknown', unknown, 'Backups', backups, 'Changed', false, 'Affected', strings(1, 0), 'Archive', "");
if action == "preview"
    showPreview(report, options.Verbosity);
    return
end
selected = runs;
token = "ARCHIVE";
if action == "restore"
    archive = chooseArchive(backups, options);
    if archive == ""
        return
    end
    [selected, payload] = readArchive(fullfile(archives, archive), root);
    checkConflicts(root, selected);
    token = "RESTORE";
elseif action == "clean-incompatible"
    selected = runs(string({runs.State}) == "Incompatible");
elseif action == "delete"
    token = "DELETE";
    fprintf('Permanent deletion cannot be undone using result management. Existing backups are retained.\n');
end
if isempty(selected)
    fprintf('No eligible experiment results.\n');
    return
end
showPlan(root, selected, action);
confirmation = options.Confirmation;
if options.Interactive && confirmation == ""
    prompt = "Type " + token + " to confirm " + action + ": ";
    if action == "delete"
        prompt = "Type DELETE to permanently delete the selected experiment results: ";
    end
    confirmation = string(options.MenuInput(char(prompt)));
end
if ~isequal(confirmation, token)
    fprintf('Operation cancelled.\n');
    return
end

pipelineLock = finalInternal.artifactWriteLock("maintenance"); %#ok<NASGU>
writeLock = finalInternal.artifactWriteLock(); %#ok<NASGU>
[currentRoot, currentArchives, currentOptions] = resultRoots(options);
assert(samePath(root, currentRoot) && samePath(archives, currentArchives), ...
    'genderRecognition:UnsafeResultsPath', 'Result paths changed after confirmation.');
if action == "restore"
    [current, payload] = readArchive(fullfile(archives, archive), root);
    assertSameInventory(selected, current);
    checkConflicts(root, selected);
    closeDashboard();
    restoreRuns(payload, root, selected, fullfile(archives, archive));
    report.Archive = fullfile(archives, archive);
else
    current = resultInventory(root, true);
    if action == "clean-incompatible"
        current = resultCompatibility(root, current, currentOptions);
        current = current(string({current.State}) == "Incompatible");
    end
    assertSameInventory(selected, current);
    closeDashboard();
    if action == "delete"
        removeRuns(root, selected);
    else
        report.Archive = archiveRuns(root, archives, selected, action);
        fprintf('Verified backup: %s\n', report.Archive);
    end
end
report.Changed = true;
report.Affected = fullfile(root, [selected.Path]);
fprintf('Result management completed.\n');
end

function closeDashboard()
for tag = ["gender-recognition-dashboard", "gender-recognition-testing-dashboard"]
    delete(findall(groot, 'Type', 'figure', 'Tag', tag));
end
end

function [root, archives, options] = resultRoots(options)
project = finalInternal.safeArtifactPath(finalInternal.root());
home = finalInternal.safeArtifactPath(string(java.lang.System.getProperty('user.home')));
root = finalInternal.safeArtifactPath(options.OutputDirectory);
[training, testing] = finalInternal.resolveTrainingPath(options.TrainingPath, options.TestingPath);
protected = [training, testing, fullfile(project, ["train", "test", "src", "scripts", "docs", ...
    "tests", ".git", ".agents", ".codex", ".github", ".aws", "references", "README.md"])];
projectResults = fullfile(project, "results");
archives = fullfile(project, "results-archive");
if ~within(root, projectResults)
    [parent, name] = fileparts(root);
    archives = fullfile(parent, name + "-archive");
end
archives = finalInternal.safeArtifactPath(archives);
assert(~within(project, root) && ~within(home, root) && ~within(project, archives) && ...
    ~within(home, archives) && ~resultPathsOverlap(root, archives) && ...
    ~resultPathsOverlap(root, fullfile(project, "results-archive")) && ...
    ~isfile(root) && ~isfile(archives), 'genderRecognition:UnsafeResultsPath', ...
    'Unsafe output or archive directory: %s / %s', root, archives);
for path = protected(protected ~= "")
    assert(~resultPathsOverlap(root, path) && ~resultPathsOverlap(archives, path), ...
        'genderRecognition:UnsafeResultsPath', 'Results or archives overlap a protected path: %s', path);
end
assert(~within(root, project) || within(root, projectResults) || within(root, fullfile(project, "tmp")), ...
    'genderRecognition:UnsafeResultsPath', 'Project output must be under results or tmp: %s', root);
assert(~any(endsWith(split(replace(root, "\", "/"), "/"), "-archive", 'IgnoreCase', ispc)), ...
    'genderRecognition:UnsafeResultsPath', 'Archive directories cannot be used as live outputs: %s', root);
end

function yes = within(a, b)
yes = samePath(a, b) || startsWith(a, strip(b, 'right', filesep) + filesep, 'IgnoreCase', ispc);
end

function yes = samePath(a, b)
yes = a == b || (ispc && strcmpi(a, b));
end

function names = availableArchives(archives, root)
names = strings(1, 0);
if ~isfolder(archives)
    return
end
items = dir(fullfile(archives, "archive-*"));
for item = reshape(items([items.isdir]), 1, [])
    try
        path = finalInternal.safeArtifactPath(fullfile(archives, item.name, "manifest.json"));
        manifest = jsondecode(fileread(path));
        if manifest.SchemaVersion == 1 && manifest.Complete && samePath(string(manifest.OutputDirectory), root)
            names(end+1) = string(item.name); %#ok<AGROW>
        end
    catch
        % Only complete, readable manifests for this output directory are offered.
    end
end
end

function name = chooseArchive(backups, options)
name = options.Archive;
if isempty(backups)
    fprintf('No completed backup is available for this output directory.\n');
    name = "";
elseif name == ""
    fprintf('Available backups:\n');
    for k = 1:numel(backups)
        fprintf(' %d. %s\n', k, backups(k));
    end
    if options.Interactive
        index = str2double(string(options.MenuInput('Backup number (0 to cancel): ')));
        if isscalar(index) && ismember(index, 1:numel(backups))
            name = backups(index);
        elseif ~isequal(index, 0)
            fprintf('Invalid backup selection.\n');
        end
    end
else
    assert(ismember(name, backups), 'genderRecognition:InvalidResultsArchive', 'Unknown backup: %s', name);
end
end

function showPreview(report, verbosity)
fprintf('Experiment results: %s\n', report.OutputDirectory);
fprintf('%-19s %5s %6s %8s %10s %7s %10s %12s\n', ...
    'Type', 'Runs', 'Compat', 'Mismatch', 'Unverified', 'Corrupt', 'Incomplete', 'Bytes');
types = [string({report.Runs.Type}), string({report.EmbeddedAttempts.Type})];
allStates = [string({report.Runs.State}), string({report.EmbeddedAttempts.State})];
bytes = [arrayfun(@(row) sum([row.Files.Bytes]), report.Runs), [report.EmbeddedAttempts.Bytes]];
bytes = reshape(bytes, 1, []);
for attempt = report.EmbeddedAttempts
    parent = find(startsWith(attempt.Path, string({report.Runs.Path}) + "/"), 1);
    bytes(parent) = bytes(parent) - attempt.Bytes;
end
for kind = reshape(unique(types, 'stable'), 1, [])
    states = allStates(types == kind);
    fprintf('%-19s %5d %6d %8d %10d %7d %10d %12d\n', kind, numel(states), ...
        nnz(states == "Compatible"), nnz(states == "Incompatible"), nnz(states == "Unverified"), ...
        nnz(states == "Corrupt"), nnz(states == "Incomplete"), sum(bytes(types == kind)));
end
if verbosity ~= "summary"
    for row = report.Runs
        fprintf(' %s | %s | %s\n', row.Path, row.State, row.Detail);
    end
    for attempt = report.EmbeddedAttempts
        fprintf(' %s | %s | %s\n', attempt.Path, attempt.State, attempt.Detail);
    end
end
fprintf('Available backups: %d (%s)\n', numel(report.Backups), report.ArchiveDirectory);
for path = report.Unknown.'
    fprintf(' Unrecognized or unsafe, retained: %s\n', path);
end
end

function showPlan(root, runs, action)
files = [runs.Files];
fprintf('%s: %d run(s), %d file(s), %d directories, %d bytes\n', action, ...
    numel(runs), numel(files), numel(runs) + sum(arrayfun(@(run) numel(run.Directories), runs)), sum([files.Bytes]));
for run = runs
    fprintf(' %s | %s | %s\n', run.Type, fullfile(root, run.Path), run.Detail);
end
end

function archive = archiveRuns(root, archives, runs, reason)
ensureDirectory(archives);
stamp = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyyMMdd-HHmmss'));
[~, id] = fileparts(tempname(archives));
archive = fullfile(archives, "archive-" + stamp + "-" + id);
createDirectory(archive);
payload = fullfile(archive, "results");
try
    copyRuns(root, payload, runs);
    assertSameInventory(runs, resultInventory(payload, true));
    manifest = struct('SchemaVersion', 1, 'CreatedUTC', finalInternal.utcNow(), ...
        'OutputDirectory', root, 'Reason', reason, 'Complete', true, ...
        'FileCount', numel([runs.Files]), 'Runs', persistentInventory(runs));
    manifestPath = fullfile(archive, 'manifest.pending.json');
    finalInternal.writeJSON(manifestPath, manifest);
    current = resultInventory(root, true);
    assertSameInventory(runs, current(ismember(string({current.Path}), [runs.Path])));
    retired = fullfile(archive, "retired");
    moveRuns(root, retired, runs);
    try
        movePath(manifestPath, fullfile(archive, 'manifest.json'));
    catch cause
        moveRuns(retired, root, runs);
        rethrow(cause)
    end
catch cause
    error('genderRecognition:ResultsArchiveFailed', 'Archive failed (%s): %s', archive, cause.message);
end
try
    removeRuns(retired, runs);
    removeEmptyParents(retired, runs);
catch cause
    warning('genderRecognition:ResultsArchiveCleanup', 'Verified backup saved. Temporary copies remain at %s: %s', ...
        retired, cause.message);
end
end

function [runs, payload] = readArchive(archive, root)
payload = finalInternal.safeArtifactPath(fullfile(archive, 'results'));
path = finalInternal.safeArtifactPath(fullfile(archive, 'manifest.json'));
manifest = jsondecode(fileread(path));
assert(isfolder(payload) && manifest.SchemaVersion == 1 && manifest.Complete && ...
    samePath(string(manifest.OutputDirectory), root), 'genderRecognition:InvalidResultsArchive', ...
    'Invalid or unrelated backup manifest: %s', archive);
[runs, unknown] = resultInventory(payload, true);
assert(isempty(unknown) && manifest.FileCount == numel([runs.Files]) && ...
    strcmp(jsonencode(manifest.Runs), jsonencode(persistentInventory(runs))), ...
    'genderRecognition:InvalidResultsArchive', 'Backup contents differ from the manifest: %s', archive);
end

function restoreRuns(payload, root, runs, archive)
[~, id] = fileparts(tempname(archive));
staging = fullfile(archive, "restore-" + id);
createDirectory(staging);
copyRuns(payload, staging, runs);
assertSameInventory(runs, resultInventory(staging, true));
moveRuns(staging, root, runs);
try
    removeEmptyParents(staging, runs);
catch cause
    warning('genderRecognition:ResultsRestoreCleanup', 'Results restored. Temporary directories remain at %s: %s', ...
        staging, cause.message);
end
end

function data = persistentInventory(runs)
data = rmfield(runs, {'State', 'Detail'});
end

function assertSameInventory(expected, actual)
assert(isequal(persistentInventory(expected), persistentInventory(actual)), ...
    'genderRecognition:ResultsChanged', 'Experiment contents changed. Preview the results and try again.');
end

function checkConflicts(root, runs)
for run = runs
    destination = finalInternal.safeArtifactPath(fullfile(root, run.Path));
    assert(~isfolder(destination) && ~isfile(destination), 'genderRecognition:ResultsRestoreConflict', ...
        'Destination already exists: %s', destination);
end
end

function copyRuns(source, destination, runs)
for run = runs
    from = fullfile(source, run.Path);
    to = fullfile(destination, run.Path);
    ensureDirectory(to);
    for directory = run.Directories.'
        ensureDirectory(fullfile(to, directory));
    end
    for file = run.Files
        java.nio.file.Files.copy(javaPath(fullfile(from, file.Path)), javaPath(fullfile(to, file.Path)), ...
            javaArray('java.nio.file.CopyOption', 0));
    end
end
end

function moveRuns(source, destination, runs)
checkConflicts(destination, runs);
completed = 0;
try
    for run = runs
        from = fullfile(source, run.Path);
        to = fullfile(destination, run.Path);
        ensureDirectory(fileparts(to));
        movePath(from, to);
        completed = completed + 1;
    end
catch cause
    for k = completed:-1:1
        relative = runs(k).Path;
        movePath(fullfile(destination, relative), fullfile(source, relative));
    end
    rethrow(cause)
end
end

function movePath(source, destination)
java.nio.file.Files.move(javaPath(source), javaPath(destination), javaArray('java.nio.file.CopyOption', 0));
end

function removeRuns(root, runs)
for run = runs
    path = fullfile(root, run.Path);
    for file = run.Files
        java.nio.file.Files.delete(javaPath(fullfile(path, file.Path)));
    end
    for k = numel(run.Directories):-1:1
        java.nio.file.Files.delete(javaPath(fullfile(path, run.Directories(k))));
    end
    java.nio.file.Files.delete(javaPath(path));
end
end

function removeEmptyParents(root, runs)
% These staging roots are unique and contain only the transaction's parents.
for run = runs
    parent = string(fileparts(fullfile(root, run.Path)));
    while within(parent, root) && ~samePath(parent, root)
        if isfolder(parent)
            children = dir(parent);
            if any(~ismember({children.name}, {'.', '..'}))
                break
            end
            java.nio.file.Files.delete(javaPath(parent));
        end
        parent = string(fileparts(parent));
    end
end
java.nio.file.Files.delete(javaPath(root));
end

function ensureDirectory(path)
java.nio.file.Files.createDirectories(javaPath(path), javaArray('java.nio.file.attribute.FileAttribute', 0));
end

function createDirectory(path)
java.nio.file.Files.createDirectory(javaPath(path), javaArray('java.nio.file.attribute.FileAttribute', 0));
end

function value = javaPath(path)
path = finalInternal.safeArtifactPath(path);
file = java.io.File(char(path));
value = file.toPath();
end

function value = readConfirmation(prompt)
value = input(prompt, 's');
end
