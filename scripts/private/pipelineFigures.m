function path = pipelineFigures(options, preparation, features, baseline, nested, info, pipelines)
stats = load(preparation, 'dataset', 'partition');
options.DiagnosticDirectory = features;
options.ShowFigures = false;
scope = options.TrainingProfile + " training dataset";
if options.Synthetic
    scope = "Synthetic fixture training dataset";
end
independent = demoIndependent(info, options, false, false);
extra = [demoPresentation.preparationPages(stats.dataset, "dataset", scope), ...
    demoPresentation.preparationPages(stats.partition, "partition", scope), ...
    demoFeaturePages(info, pipelines, options), demoPresentation.modelPages(info, pipelines, independent)];
search = demoSearchPages(nested, options.Verbosity);
data = search([search.Name] == "Inner-fold candidate performance").Table;
page = demoPresentation.page("Nested search candidates", [1 1], @(ax) drawCandidates(ax, data), ...
    scope + " | nested CV | mean inner-fold AUC per candidate, grouped by outer fold and method");
path = demoFigures(options, baseline, nested, [extra, page]);
end

function drawCandidates(ax, rows)
hold(ax, 'on');
methods = unique(rows.Method, 'stable');
for k = 1:numel(methods)
    subset = rows(rows.Method == methods(k), :);
    scatter(ax, subset.('Outer fold') + 0.12*(k-2.5), subset.('Mean inner AUC'), ...
        20, 'filled', 'DisplayName', methods(k));
end
xlabel(ax, 'Outer fold'); xticks(ax, 1:5);
ylabel(ax, 'Mean inner-fold AUC'); ylim(ax, [0 1]); legend(ax, 'Location', 'best');
end
