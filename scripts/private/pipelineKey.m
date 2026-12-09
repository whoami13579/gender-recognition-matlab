function key = pipelineKey(options, identity, source)
config = crossValidationConfig(options.SyntheticCVOverrides);
config = rmfield(config, {'TrainingPath','OutputDirectory','GeneratePlots','PlotFoldROC','ExportResults','Mode'});
key = finalInternal.checksum(struct('Version', 1, 'Source', source, ...
    'Dataset', string(identity.Digest), 'Samples', identity.SampleCount, ...
    'Synthetic', options.Synthetic, 'Config', config), false);
end
