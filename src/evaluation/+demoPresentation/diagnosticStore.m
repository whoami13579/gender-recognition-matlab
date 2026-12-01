function [data, reason] = diagnosticStore(action, output, kind, identity)
%DIAGNOSTICSTORE Publish or find versioned, dataset-bound local projections.
parent = fullfile(finalInternal.resolvePath(output), "diagnostics");
data = [];
reason = "";
if action == "save"
    [status, revision] = system(sprintf('git -C "%s" rev-parse HEAD', finalInternal.root()));
    assert(status == 0, 'genderRecognition:DemoDiagnosticSource', 'Could not record the source revision.');
    [directory, stage] = finalInternal.newRun(parent, kind + "-");
    data = identity;
    data.Revision = string(strtrim(revision));
    manifest = struct('SchemaVersion', 1, 'Kind', kind, 'DatasetSHA256', data.DatasetSHA256, ...
        'Revision', data.Revision, 'Scope', data.Scope, 'NumSamples', data.NumSamples, ...
        'Preprocessing', data.Preprocessing, 'ImageSize', data.ImageSize);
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
        meta = jsondecode(fileread(fullfile(file.folder, file.name)));
        assert(meta.SchemaVersion == 1 && string(meta.Kind) == kind && ...
            matches(string(meta.Revision), regexpPattern("^[0-9a-f]{40}$")));
        if ~strcmpi(meta.DatasetSHA256, identity.Digest) || meta.NumSamples ~= identity.SampleCount
            reason = "Saved projection diagnostic belongs to another training dataset.";
            continue
        end
        if isfield(identity, 'Preprocessing') && ...
                ~strcmp(jsonencode(meta.Preprocessing), jsonencode(identity.Preprocessing))
            reason = "Saved projection diagnostic uses different preprocessing settings.";
            continue
        end
        path = fullfile(file.folder, 'projection.mat');
        assert(strcmpi(meta.SHA256, finalInternal.checksum(path, true)));
        saved = load(path, 'data');
        validate(saved.data, meta, kind);
        data = saved.data;
        reason = "";
        return
    catch
        reason = "A saved projection diagnostic is corrupt or has an unsupported schema.";
    end
end
end

function validate(d, meta, kind)
assert(isscalar(d) && d.Kind == kind && d.Scope == string(meta.Scope) && ...
    startsWith(d.Scope, "complete training dataset") && isempty(d.FoldNumber) && ...
    d.DatasetSHA256 == string(meta.DatasetSHA256) && d.Revision == string(meta.Revision) && ...
    d.NumSamples == meta.NumSamples && isequal(d.ImageSize, meta.ImageSize(:).') && ...
    numel(d.ImageSize) == 3 && all(d.ImageSize > 0 & d.ImageSize == fix(d.ImageSize)) && ...
    any(d.ImageSize(3) == [1 3]) && ...
    strcmp(jsonencode(d.Preprocessing), jsonencode(meta.Preprocessing)) && ...
    (~d.Preprocessing.Grayscale || d.ImageSize(3) == 1) && ...
    (isempty(d.Preprocessing.ImageSize) || isequal(d.Preprocessing.ImageSize, d.ImageSize(1:2))) && ...
    d.Preprocessing.IntensityScaling == "unit" && ...
    isequal(size(d.Labels), [d.NumSamples 1]) && all(ismember(d.Labels, [0 1])) && ...
    size(d.Coordinates,1) == d.NumSamples && isreal(d.Coordinates) && isfloat(d.Coordinates) && ...
    all(isfinite(d.Coordinates), 'all'));
if kind == "pca"
    n = numel(d.Eigenvalues);
    assert(d.Retained >= 1 && d.Retained <= n && d.Retained == fix(d.Retained) && ...
        size(d.Coordinates,2) == min(2, d.Retained) && ...
        isequal(size(d.Components), [prod(d.ImageSize), min(4, d.Retained)]) && ...
        all(isfinite(d.Components), 'all') && all(isfinite(d.Eigenvalues) & d.Eigenvalues >= 0) && ...
        numel(d.ExplainedVariance) == n && numel(d.CumulativeVariance) == n && ...
        all(d.ExplainedVariance >= 0 & d.ExplainedVariance <= 1) && ...
        all(d.CumulativeVariance >= 0 & d.CumulativeVariance <= 1) && all(diff(d.CumulativeVariance) >= 0));
else
    assert(size(d.Coordinates,2) == 1 && numel(d.Means) == 2 && numel(d.Variances) == 2 && ...
        all(isfinite(d.Means)) && all(isfinite(d.Variances) & d.Variances >= 0) && isfinite(d.Separation));
end
end
