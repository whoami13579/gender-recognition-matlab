function [metadata, records] = demoTestAttempt(directory, bundle)
% Validate a saved attempt against the frozen bundle without reading test images.
[metadata, ~] = finalInternal.readTestMetadata(directory);
if ~isempty(bundle)
    matches = finalInternal.recordedProfile(metadata) == finalInternal.recordedProfile(bundle) && ...
        string(metadata.TrainingRevision) == bundle.Revision && ...
        string(metadata.TrainingConfigurationSHA256) == bundle.ConfigurationSHA256 && ...
        string(metadata.FrozenUTC) == bundle.FrozenUTC && ...
        string(metadata.TrainingCompletedUTC) == bundle.CompletedUTC;
    if isfield(metadata, 'ModelManifestSHA256')
        matches = matches && string(metadata.ModelManifestSHA256) == bundle.ManifestSHA256;
    end
    if isfield(metadata,'TrainingStats')
        matches = matches && isfield(bundle,'TrainingStats') && isequaln(metadata.TrainingStats,bundle.TrainingStats);
    end
    if metadata.SchemaVersion >= 2
        matches = matches && isequal(reshape(string(metadata.Methods), 1, []), string({bundle.Configurations.Method}));
    end
    assert(matches, 'genderRecognition:DemoIndependentMismatch', ...
        'The selected independent attempt belongs to a different frozen bundle or data scope.');
end
records = struct([]);
if string(metadata.Status) == "complete"
    records = loadIndependentTestRun(directory);
    assert(isfield(metadata, 'TestingPath') && ischar(metadata.TestingPath) && ...
        isrow(metadata.TestingPath) && strlength(string(metadata.TestingPath)) > 0, ...
        'genderRecognition:DemoProvenanceUnavailable', ...
        'The selected completed attempt has no recorded testing directory (%s).', directory);
end
end
