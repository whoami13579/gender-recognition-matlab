function digest = pipelineArtifactDigest(path)
% Hash the relative names and bytes of the published files, independent of mtimes.
if isfile(path)
    digest = finalInternal.checksum(path, true);
    return
end
assert(isfolder(path), 'genderRecognition:PipelineArtifact', 'Missing artifact: %s', path);
entries = dir(fullfile(path, '**', '*'));
entries = entries(~[entries.isdir]);
assert(~isempty(entries), 'genderRecognition:PipelineArtifact', 'Empty artifact: %s', path);
% Independently published evaluations can be added to an existing model bundle.
if isfile(fullfile(path, 'model-manifest.json'))
    folders = replace(string({entries.folder}), filesep, "/") + "/";
    root = replace(string(path), filesep, "/") + "/";
    entries = entries(~startsWith(folders, root + "independent-test/") & ...
        ~startsWith(folders, root + "general-evaluation/") & ...
        ~startsWith(folders, root + "retrospective-validation/"));
end
names = strings(numel(entries), 1);
hashes = names;
for k = 1:numel(entries)
    file = string(fullfile(entries(k).folder, entries(k).name));
    names(k) = replace(extractAfter(file, strlength(path) + 1), filesep, "/");
    hashes(k) = finalInternal.checksum(file, true);
end
[names, order] = sort(names);
digest = finalInternal.checksum([names, hashes(order)], false);
end
