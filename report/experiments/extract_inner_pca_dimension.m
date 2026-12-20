function extract_inner_pca_dimension(nestedRunDir, outputDir)
%EXTRACT_INNER_PCA_DIMENSION Inner-CV scores of K = 10, 20, 40 from a nested run.
%   EXTRACT_INNER_PCA_DIMENSION(NESTEDRUNDIR, OUTPUTDIR) reads the saved
%   hyperparameter-search.json and writes inner-pca-dimension-folds.csv and
%   inner-pca-dimension-summary.csv. It fits nothing.
%
%   Scope "nested-inner": each outer fold's 4-fold inner search on that
%   fold's 160 training images. Scope "final-search": the 4-fold search on
%   all 200 images that selected the frozen configuration. Neither is an
%   outer-CV estimate. Only candidates that differ from the baseline in
%   PCA.NumComponents alone are reported, so each row compares K on
%   identical inner folds with otherwise identical settings.
arguments
    nestedRunDir (1,1) string
    outputDir (1,1) string
end
search = jsondecode(fileread(fullfile(nestedRunDir, 'hyperparameter-search.json')));
methods = string(search.Methods(:)).';
numOuter = numel(search.Inner);
rows = table();
for m = find(startsWith(methods, "pca-"))
    for fold = 1:numOuter
        selection = item(search.Searches, (m - 1) * numOuter + fold);
        assert(string(selection.Method) == methods(m), 'Unexpected search order.');
        rows = [rows; candidateRows(selection, "nested-inner", fold)]; %#ok<AGROW>
    end
    final = item(search.FinalSearch.Selections, m);
    assert(string(final.Method) == methods(m), 'Unexpected final search order.');
    rows = [rows; candidateRows(final, "final-search", 0)]; %#ok<AGROW>
end
rows = sortrows(rows, {'Scope', 'Method', 'K', 'OuterFold'});
if ~isfolder(outputDir)
    mkdir(outputDir);
end
writetable(rows, fullfile(outputDir, 'inner-pca-dimension-folds.csv'));

keys = unique(rows(:, {'Scope', 'Method', 'K'}), 'rows');
summary = table();
for g = 1:height(keys)
    part = rows(rows.Scope == keys.Scope(g) & rows.Method == keys.Method(g) & rows.K == keys.K(g), :);
    row = keys(g, :);
    row.NumOuterFolds = height(part);
    row.MeanAccuracy = mean(part.InnerMeanAccuracy);
    row.StdAccuracy = stdOrNaN(part.InnerMeanAccuracy);
    row.MeanAUC = mean(part.InnerMeanAUC);
    row.StdAUC = stdOrNaN(part.InnerMeanAUC);
    row.TimesSelected = nnz(part.Selected);
    summary = [summary; row]; %#ok<AGROW>
end
writetable(summary, fullfile(outputDir, 'inner-pca-dimension-summary.csv'));
disp(summary);
end

function rows = candidateRows(selection, scope, outerFold)
candidates = selection.Candidates;
base = withoutComponents(item(candidates, 1).Configuration);
rows = table();
for c = 1:numel(candidates)
    candidate = item(candidates, c);
    if ~strcmp(withoutComponents(candidate.Configuration), base)
        continue  % another factor changed
    end
    folds = candidate.Folds;
    accuracy = arrayfun(@(k) item(folds, k).Accuracy, 1:numel(folds));
    auc = arrayfun(@(k) item(folds, k).AUC, 1:numel(folds));
    validation = arrayfun(@(k) item(folds, k).NumValidationSamples, 1:numel(folds));
    assert(abs(mean(accuracy) - candidate.MeanAccuracy) < 1e-12 && abs(mean(auc) - candidate.MeanAUC) < 1e-12);
    rows = [rows; table(scope, string(selection.Method), candidate.Configuration.PCA.NumComponents, ...
        outerFold, numel(folds), validation(1), mean(accuracy), mean(auc), ...
        c == selection.SelectedIndex, 'VariableNames', {'Scope', 'Method', 'K', 'OuterFold', ...
        'NumInnerFolds', 'ValidationPerInnerFold', 'InnerMeanAccuracy', 'InnerMeanAUC', 'Selected'})]; %#ok<AGROW>
end
assert(isequal(sort(rows.K).', [10 20 40]), 'Expected PCA candidates 10, 20 and 40.');
end

function text = withoutComponents(configuration)
configuration.PCA.NumComponents = [];
configuration.Preprocessing.ImageSize = reshape(configuration.Preprocessing.ImageSize, 1, []);
text = jsonencode(configuration);
end

function value = item(collection, index)
% jsondecode returns struct arrays or cell arrays depending on field consistency.
if iscell(collection)
    value = collection{index};
else
    value = collection(index);
end
end

function value = stdOrNaN(values)
if numel(values) > 1
    value = std(values);
else
    value = NaN;
end
end
