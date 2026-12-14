function [data, reason] = diagnosticStore(action, output, kind, identity)
%DIAGNOSTICSTORE Publish or find versioned, dataset-bound local projections.
parent = fullfile(finalInternal.resolvePath(output), "diagnostics");
data = [];
reason = "";
if action == "save"
    writeLock = finalInternal.artifactWriteLock(); %#ok<NASGU>
    [status, revision] = system(sprintf('git -C "%s" rev-parse HEAD', finalInternal.root()));
    assert(status == 0, 'genderRecognition:DemoDiagnosticSource', 'Could not record the source revision.');
    [directory, stage] = finalInternal.newRun(parent, kind + "-");
    data = identity;
    data.Revision = string(strtrim(revision));
    manifest = struct('SchemaVersion', 1, 'Kind', kind, 'DatasetSHA256', data.DatasetSHA256, ...
        'Revision', data.Revision, 'Scope', data.Scope, 'NumSamples', data.NumSamples, ...
        'Preprocessing', data.Preprocessing, 'ImageSize', data.ImageSize);
    if isfield(data,'TrainingProfile')
        manifest.TrainingProfile = data.TrainingProfile;
    end
    file = fullfile(stage, 'projection.mat');
    save(file, 'data', '-v7');
    manifest.SHA256 = finalInternal.checksum(file, true);
    finalInternal.writeJSON(fullfile(stage, 'diagnostic.json'), manifest);
    finalInternal.moveArtifact(stage, directory);
    reason = directory;
    return
end
files = dir(fullfile(parent, kind + "-*", "diagnostic.json"));
[~, order] = sort([files.datenum], 'descend');
reason = "No saved projection diagnostic.";
for k = order
    file = files(k);
    if endsWith(file.folder, ".incomplete")
        continue
    end
    try
        [saved, meta] = demoPresentation.readDiagnostic(file.folder, kind);
        reason = demoPresentation.diagnosticMismatch(meta, identity);
        if reason ~= ""
            continue
        end
        data = saved;
        reason = "";
        return
    catch
        reason = "A saved projection diagnostic is corrupt or has an unsupported schema.";
    end
end
end
