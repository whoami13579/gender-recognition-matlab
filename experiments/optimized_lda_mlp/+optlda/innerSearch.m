function selection = innerSearch(store, y, subjects, rows, folds, spec, enabled, progress)
%INNERSEARCH Pre-registered staged search on one training partition.
%   Reads only store rows ROWS (the training partition) and their labels.
%   FOLDS are subject-grouped inner folds over 1:numel(ROWS). ENABLED lists
%   the stage names to run; disabled stages keep the incumbent setting.
arguments
    store
    y
    subjects
    rows
    folds
    spec
    enabled (1, :) string
    progress = @(message) []
end
started = tic;
yP = y(rows);
incumbent = spec.Original;
incumbentRow = [];
repCache = containers.Map('KeyType', 'char', 'ValueType', 'any');
stages = struct('Name', {}, 'Enabled', {}, 'Configurations', {}, 'Table', {}, 'SelectedIndex', {});
thresholdRule = "default";
for s = 1:numel(spec.Stages)
    stage = spec.Stages(s);
    record = struct('Name', stage.Name, 'Enabled', ismember(stage.Name, enabled), ...
        'Configurations', {{}}, 'Table', [], 'SelectedIndex', []);
    if ~record.Enabled
        stages(end + 1) = record; %#ok<AGROW>
        continue
    end
    if isempty(incumbentRow)
        incumbentRow = optlda.evaluateCandidate(store, y, subjects, rows, folds, incumbent, repCache);
    end
    if stage.Name == "threshold"
        [thresholdRule, record] = thresholdStage(yP, folds, incumbentRow, stage, record);
        stages(end + 1) = record; %#ok<AGROW>
        continue
    end
    configs = cellfun(@(o) optlda.mergeConfig(incumbent, o), stage.Candidates, 'UniformOutput', false);
    table = repmat(incumbentRow, numel(configs), 1);
    firstNew = 1 + isequaln(configs{1}, incumbent);
    for c = firstNew:numel(configs)
        progress(sprintf('  stage %s: candidate %d/%d', stage.Name, c, numel(configs)));
        table(c) = optlda.evaluateCandidate(store, y, subjects, rows, folds, configs{c}, repCache);
    end
    chosen = optlda.rankCandidates(table);
    if isempty(chosen)
        error('optlda:NoValidCandidate', 'No candidate completed every inner fold in stage %s.', stage.Name);
    end
    incumbent = configs{chosen};
    incumbentRow = table(chosen);
    record.Configurations = configs;
    record.Table = rmfield(table, 'OOFLogits');
    record.SelectedIndex = chosen;
    stages(end + 1) = record; %#ok<AGROW>
end
if isempty(incumbentRow)
    incumbentRow = optlda.evaluateCandidate(store, y, subjects, rows, folds, incumbent, repCache);
end
incumbent.Threshold.Rule = thresholdRule;
thresholdLogit = optlda.selectThreshold(yP, incumbentRow.OOFLogits, thresholdRule);
selection = struct('SelectedConfiguration', incumbent, 'ThresholdRule', thresholdRule, ...
    'ThresholdLogit', thresholdLogit, 'ThresholdProbability', 1 / (1 + exp(-thresholdLogit)), ...
    'InnerSummary', rmfield(incumbentRow, 'OOFLogits'), 'OOFLogits', incumbentRow.OOFLogits, ...
    'Stages', stages, 'EnabledStages', enabled, 'NumTrainingRows', numel(rows), ...
    'Seconds', toc(started));
end

function [rule, record] = thresholdStage(yP, folds, base, stage, record)
rules = string(cellfun(@(c) c.Threshold.Rule, stage.Candidates, 'UniformOutput', false));
K = numel(folds);
table = repmat(rmfield(base, 'OOFLogits'), numel(rules), 1);
for r = 1:numel(rules)
    predicted = NaN(size(yP));
    accuracy = zeros(1, K);
    for k = 1:K
        val = folds(k).ValidationIndices;
        others = folds(k).TrainIndices;
        t = optlda.selectThreshold(yP(others), base.OOFLogits(others), rules(r));
        predicted(val) = base.OOFLogits(val) > t;
        accuracy(k) = mean(predicted(val) == yP(val));
    end
    table(r).Correct = nnz(predicted == yP);
    table(r).FoldAccuracy = accuracy;
    table(r).MeanAccuracy = mean(accuracy);
    table(r).StdAccuracy = std(accuracy);
end
chosen = optlda.rankCandidates(table);
rule = rules(chosen);
record.Configurations = stage.Candidates;
record.Table = table;
record.SelectedIndex = chosen;
end
