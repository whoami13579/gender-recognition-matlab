function result = nestedCV(store, y, subjects, spec, ablation, options)
%NESTEDCV Estimate a complete optimization procedure with outer folds.
%   The outer partition matches the project (5 subject-grouped folds, seed
%   42); inner partitions match its nested search (4 folds, seed 42). For
%   each outer fold the staged search sees only the outer-training rows;
%   the outer-validation rows are scored once by the refitted model.
%   ABLATION is a row of spec.Ablations. Completed folds are checkpointed.
arguments
    store
    y (:, 1) double
    subjects (:, 1) string
    spec (1, 1) struct
    ablation (1, 1) struct
    options.CheckpointDirectory (1, 1) string = ""
    options.Progress = @(message) []
end
[outer, partition] = createFolds(y, subjects, spec.OuterPartition);
folds = cell(numel(outer), 1);
for f = 1:numel(outer)
    checkpoint = "";
    if strlength(options.CheckpointDirectory) > 0
        checkpoint = fullfile(options.CheckpointDirectory, sprintf('%s-outer-%d.mat', ablation.Name, f));
        if isfile(checkpoint)
            loaded = load(checkpoint, 'fold');
            folds{f} = loaded.fold;
            options.Progress(sprintf('%s | outer fold %d/%d restored from checkpoint', ablation.Name, f, numel(outer)));
            continue
        end
    end
    options.Progress(sprintf('%s | outer fold %d/%d', ablation.Name, f, numel(outer)));
    rows = outer(f).TrainIndices;
    held = outer(f).ValidationIndices;
    inner = createFolds(y(rows), subjects(rows), spec.InnerPartition);
    selection = optlda.innerSearch(store, y, subjects, rows, inner, spec, ablation.Stages, options.Progress);
    fold = optlda.fitAndScore(store, y, subjects, rows, held, selection.SelectedConfiguration, ...
        selection.ThresholdLogit);
    fold.Fold = f;
    fold.Selection = rmfield(selection, 'OOFLogits');
    fold.InnerFolds = inner;
    folds{f} = fold;
    if strlength(checkpoint) > 0
        save(checkpoint, 'fold', '-v7.3');
    end
end
result = optlda.summarizeFolds(vertcat(folds{:}), y, subjects);
result.Ablation = ablation;
result.Partition = partition;
result.OuterFolds = outer;
end
