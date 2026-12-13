function s = seedStability(store, y, subjects, spec, finalConfig)
%SEEDSTABILITY Fixed-configuration five-fold CV across predefined MLP seeds.
%   Seeds come from the protocol; none is chosen by performance. The final
%   configuration was selected with all training data, so its fixed CV is
%   selection-biased and only complements the nested estimate.
seeds = spec.StabilitySeeds;
names = ["original", "optimized"];
configs = {spec.Original, finalConfig};
s = struct('Seeds', seeds, 'Names', names, 'Accuracy', NaN(2, numel(seeds)), ...
    'AUC', NaN(2, numel(seeds)), 'Runs', {cell(2, numel(seeds))});
for c = 1:2
    for k = 1:numel(seeds)
        config = configs{c};
        config.MLP.RandomSeed = seeds(k);
        result = optlda.fixedCV(store, y, subjects, spec, config);
        s.Accuracy(c, k) = result.MeanAccuracy;
        s.AUC(c, k) = result.MeanAUC;
        s.Runs{c, k} = rmfield(result, 'Folds');
        if seeds(k) == spec.Original.MLP.RandomSeed && c == 1
            s.FixedOriginal = result;
        elseif seeds(k) == spec.Original.MLP.RandomSeed
            s.FixedOptimized = result;
        end
    end
end
end
