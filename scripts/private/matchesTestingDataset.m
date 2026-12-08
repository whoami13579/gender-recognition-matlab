function match = matchesTestingDataset(metadata, directory, audit)
% A legacy attempt can also prove its identity via the saved integrity report.
match = false;
if audit.Status ~= "passed"
    return
end
if isfield(metadata, 'DatasetSHA256')
    fingerprint = string(metadata.DatasetSHA256);
else
    path = fullfile(directory, "dataset-integrity.json");
    if ~isfile(path)
        return
    end
    integrity = jsondecode(fileread(path));
    if ~isfield(integrity, 'DecodedSHA256') || ~ischar(integrity.DecodedSHA256) || ~isrow(integrity.DecodedSHA256)
        return
    end
    fingerprint = string(integrity.DecodedSHA256);
end
match = fingerprint == audit.DecodedSHA256;
end
