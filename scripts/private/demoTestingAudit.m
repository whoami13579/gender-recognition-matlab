function audit = demoTestingAudit(bundle, testingPath)
% Audit the configured dataset against the selected, verified frozen bundle.
manifestPath = fullfile(bundle.OutputDirectory, "model-manifest.json");
assert(finalInternal.checksum(manifestPath, true) == bundle.ManifestSHA256, ...
    'genderRecognition:FrozenConfigurationMismatch', 'The frozen bundle changed after selection.');
[~, ~, frozen, training, index] = finalInternal.readBundle(bundle.OutputDirectory);
audit = finalInternal.inspectTestingDataset(testingPath, training, index, frozen.Synthetic);
end
