function reason = diagnosticMismatch(meta, identity)
% Return why a verified projection does not match the requested diagnostic.
reason = "";
if ~strcmpi(meta.DatasetSHA256, identity.Digest) || meta.NumSamples ~= identity.SampleCount
    reason = "Saved projection diagnostic belongs to another training dataset.";
elseif isfield(identity,'TrainingProfile') && ...
        ((isfield(meta,'TrainingProfile') && ~strcmp(meta.TrainingProfile,identity.TrainingProfile)) || ...
        (~isfield(meta,'TrainingProfile') && strcmp(identity.TrainingProfile,'general')))
    reason = "Saved diagnostic belongs to another training profile.";
elseif isfield(identity, 'Preprocessing') && ...
        ~strcmp(jsonencode(meta.Preprocessing), jsonencode(identity.Preprocessing))
    reason = "Saved projection diagnostic uses different preprocessing settings.";
end
end
