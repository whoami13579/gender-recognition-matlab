function pages = demoSearchPages(run, verbosity, report)
% Optional training-side search evidence. Verified outer records stay usable.
s = demoPresentation.style();
outer = struct2table(run.Records, 'AsArray', true);
[~, method] = ismember(outer.Method, s.Methods);
[~, order] = sortrows([outer.FoldNumber, method]);
outer = outer(order,:);
rows = cell(numel(s.Methods) * numel(run.Folds), 1);
for k = 1:numel(rows)
    rows{k} = compactConfiguration(outer.Configuration(k));
end
[~, order] = ismember(outer.Method, s.Methods);
effective = table(outer.FoldNumber, reshape(s.ShortNames(order), [], 1), string(rows), ...
    'VariableNames', {'Outer fold','Method','Effective outer-fit settings'});
pages = demoPresentation.page("Outer-fold fitted settings", [0 0], [], ...
    "Effective settings from the verified outer evaluation records.", effective);

evidence = [];
searchPath = fullfile(run.OutputDirectory, "hyperparameter-search.json");
try
    if ~isfile(searchPath)
        error('genderRecognition:DemoOptionalSearchMissing', 'Optional search file is missing.');
    end
    evidence = jsondecode(fileread(searchPath));
    [candidates, choices] = outerEvidence(evidence, run, s);
    note = "Training-only inner validation within each outer fit | " + run.Config.Search.NumFolds + ...
        " inner folds | recorded search time " + compose("%.3f s", evidence.SearchSeconds);
    pages(end+1) = demoPresentation.page("Inner-fold candidate performance", [0 0], [], note, candidates);
    pages(end+1) = demoPresentation.page("Inner-fold selections", [0 0], [], note, choices);
catch cause
    printDiagnostic(cause, verbosity);
    evidence = [];
    notes = "Optional hyperparameter search evidence is invalid. See Outer-fold fitted settings.";
    if strcmp(cause.identifier, 'genderRecognition:DemoOptionalSearchMissing')
        notes = "Optional hyperparameter-search.json is missing. See Outer-fold fitted settings.";
    end
    pages(end+1) = demoPresentation.page("Inner-fold search unavailable", [0 0], [], notes);
end

try
    path = fullfile(run.OutputDirectory, "configuration-recommendations.json");
    assert(isfile(path) && string(run.Metadata.FinalSelectionStatus) == "complete");
    recommendations = jsondecode(fileread(path));
    assert(isstruct(recommendations) && numel(recommendations) == numel(s.Methods) && ...
        isequal(string({recommendations.Method}), s.Methods));
    note = "Training-only configuration selection across the complete training dataset.";
    reasons = repmat("Candidate-level evidence unavailable.", numel(s.Methods), 1);
    if ~isempty(evidence)
        final = evidence.FinalSearch;
        assert(string(final.Status) == "complete" && numel(final.Selections) == numel(s.Methods) && ...
            validSeconds(final.Seconds) && abs(final.Seconds - run.Metadata.FinalSelectionSeconds) < 1e-6);
        verifyPartition(final, run.Config.Search, numel(run.Partition.SampleToFold));
        note = note + " | recorded search time " + compose("%.3f s", final.Seconds);
    end
    settings = strings(numel(s.Methods), 1);
    for k = 1:numel(s.Methods)
        recommendation = recommendations(k);
        cfg = checkedConfig(recommendation);
        settings(k) = cfg;
        if ~isempty(evidence)
            selection = final.Selections(k);
            validateSelection(selection, s.Methods(k), run.Config.Search.NumFolds);
            assert(isequaln(selection.SelectedConfiguration, recommendation.Configuration));
            reasons(k) = string(selection.SelectionReason);
        end
    end
    rows = table(s.Names.', settings, reasons, 'VariableNames', {'Method','Recommended settings','Selection rationale'});
    pages(end+1) = demoPresentation.page("Full-training recommendations", [0 0], [], note, rows);
catch cause
    printDiagnostic(cause, verbosity);
    pages(end+1) = demoPresentation.page("Full-training recommendations", [0 0], [], ...
        "Full-training recommendations are missing, incomplete or incompatible with the saved selection evidence.");
end
if nargin > 2 && report
    for page = pages
        fprintf('%s | %s\n', page.Name, strjoin(page.Note, " "));
        if ~isempty(page.Table)
            disp(page.Table);
        end
    end
end
end

function printDiagnostic(cause, verbosity)
if verbosity == "debug"
    fprintf(2, '%s\n', getReport(cause, 'extended', 'hyperlinks', 'off'));
end
end

function [candidates, selected] = outerEvidence(evidence, run, s)
assert(isequal(reshape(string(evidence.Methods), 1, []), s.Methods) && ...
    validSeconds(evidence.SearchSeconds) && abs(evidence.SearchSeconds - run.Metadata.SearchSeconds) < 1e-6);
assert(numel(evidence.Searches) == numel(run.Folds)*numel(s.Methods));
assert(numel(evidence.Inner) == numel(run.Folds));
searches = reshape(evidence.Searches, numel(run.Folds), []);
candidateRows = cell(0, 8);
selectedRows = cell(0, 5);
for fold = 1:size(searches, 1)
    verifyPartition(evidence.Inner(fold), run.Config.Search, numel(run.Folds(fold).TrainIndices));
    for method = 1:size(searches, 2)
        selection = searches(fold, method);
        validateSelection(selection, s.Methods(method), run.Config.Search.NumFolds);
        records = run.Records([run.Records.FoldNumber] == fold & [run.Records.Method] == s.Methods(method));
        effective = finalInternal.effectiveConfig(struct('Method', s.Methods(method), ...
            'Configuration', selection.SelectedConfiguration));
        assert(isscalar(records) && sameConfiguration(effective, records.Configuration));
        selectedRows(end+1,:) = {fold, s.ShortNames(method), selection.SelectedIndex, ...
            compactConfiguration(selection.SelectedConfiguration), string(selection.SelectionReason)}; %#ok<AGROW>
        for k = 1:numel(selection.Candidates)
            candidate = selection.Candidates(k);
            auc = NaN;
            accuracy = NaN;
            if candidate.Valid
                auc = candidate.MeanAUC;
                accuracy = 100*candidate.MeanAccuracy;
            end
            candidateRows(end+1,:) = {fold, s.ShortNames(method), k, auc, accuracy, candidate.Seconds, ...
                candidate.Valid, compactConfiguration(candidate.Configuration)}; %#ok<AGROW>
        end
    end
end
candidates = cell2table(candidateRows, 'VariableNames', ...
    {'Outer fold','Method','Candidate','Mean inner AUC','Mean inner accuracy (%)','Seconds','Valid','Settings'});
selected = cell2table(selectedRows, 'VariableNames', ...
    {'Outer fold','Method','Candidate','Selected settings','Selection rationale'});
end

function verifyPartition(saved, config, numSamples)
partition = saved.Partition;
assignment = partition.SampleToFold(:);
assert(partition.GroupBySubject && partition.Stratified && partition.NumFolds == config.NumFolds && ...
    partition.RandomSeed == config.RandomSeed && numel(saved.Folds) == config.NumFolds && ...
    numel(assignment) == numSamples && isequal(unique(assignment).', 1:config.NumFolds) && ...
    numel(partition.SubjectOverlapCounts) == config.NumFolds && all(partition.SubjectOverlapCounts == 0));
for fold = 1:config.NumFolds
    assert(isequal(sort(saved.Folds(fold).ValidationIndices(:)), find(assignment == fold)) && ...
        isequal(sort(saved.Folds(fold).TrainIndices(:)), find(assignment ~= fold)));
end
end

function validateSelection(selection, method, numFolds)
assert(string(selection.Method) == method && validSeconds(selection.Seconds) && ...
    strlength(string(selection.SelectionReason)) > 0 && strlength(string(selection.SelectionRule)) > 0);
rows = selection.Candidates;
assert(~isempty(rows) && islogical([rows.Valid]));
valid = find([rows.Valid]);
assert(~isempty(valid));
for k = 1:numel(rows)
    candidate = rows(k);
    assert(validSeconds(candidate.Seconds) && numel(candidate.Folds) == numFolds);
    checkedConfig(struct('Method', method, 'Configuration', candidate.Configuration));
    if candidate.Valid
        assert(inUnitInterval(candidate.MeanAUC) && inUnitInterval(candidate.MeanAccuracy) && ...
            validSeconds(candidate.MeanCombinedParameters) && ...
            abs(candidate.MeanAUC - mean([candidate.Folds.AUC])) < 1e-12 && ...
            abs(candidate.MeanAccuracy - mean([candidate.Folds.Accuracy])) < 1e-12 && ...
            abs(candidate.MeanCombinedParameters - mean([candidate.Folds.CombinedParameters])) < 1e-12);
    end
end
auc = [rows(valid).MeanAUC];
valid = valid(max(auc) - auc <= 1e-12);
accuracy = [rows(valid).MeanAccuracy];
valid = valid(max(accuracy) - accuracy <= 1e-12);
parameters = [rows(valid).MeanCombinedParameters];
valid = valid(parameters == min(parameters));
assert(isequal(selection.SelectedIndex, valid(1)) && ...
    isequaln(selection.SelectedConfiguration, rows(valid(1)).Configuration));
end

function cfg = checkedConfig(row)
config = crossValidationConfig(struct('Pipeline', row.Configuration));
effective = finalInternal.effectiveConfig(struct('Method', string(row.Method), 'Configuration', config.Pipeline));
cfg = compactConfiguration(effective);
end

function value = compactConfiguration(config)
value = string(jsonencode(config));
end

function equal = sameConfiguration(a, b)
equal = true;
for block = ["Preprocessing", "Projection", "Classifier"]
    equal = equal && strcmp(jsonencode(orderfields(a.(block))), jsonencode(orderfields(b.(block))));
end
end

function valid = validSeconds(value)
valid = isnumeric(value) && isscalar(value) && isfinite(value) && value >= 0;
end

function valid = inUnitInterval(value)
valid = validSeconds(value) && value <= 1;
end
