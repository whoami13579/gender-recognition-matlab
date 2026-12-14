function key = pipelineKey(options, identity, source)
settings = options.SyntheticCVOverrides;
settings.TrainingProfile = options.TrainingProfile;
config = crossValidationConfig(settings);
config = rmfield(config, {'TrainingPath','OutputDirectory','GeneratePlots','PlotFoldROC','ExportResults','Mode'});
key = finalInternal.checksum(struct('Version', 2, 'TrainingProfile', options.TrainingProfile, 'Source', source, ...
    'Dataset', string(identity.Digest), 'Samples', identity.SampleCount, ...
    'Synthetic', options.Synthetic, 'Config', config), false);
end
