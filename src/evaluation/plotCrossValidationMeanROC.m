function plotCrossValidationMeanROC(results, ax, titlePrefix)
%PLOTCROSSVALIDATIONMEANROC Draw the saved mean curves for one CV run.
s = demoPresentation.style();
[known, order] = ismember(results.Methods, s.Methods);
assert(all(known), 'genderRecognition:InvalidCVRecords', 'Unknown CV method.');
names = s.ShortNames(order);
hold(ax, 'on');
plot(ax, [0 1], [0 1], '--', 'Color', [0.65 0.65 0.65], 'DisplayName', 'Random ranking');
for k = 1:numel(names)
    curve = results.MeanROC(k);
    if curve.NumValidCurves > 0
        label = sprintf('%s (mean AUC %.3f)', names(k), results.Summary.MeanAUC(k));
        if isnan(results.Summary.MeanAUC(k))
            label = sprintf('%s (%d valid folds)', names(k), curve.NumValidCurves);
        end
        plot(ax, curve.FPR, curve.TPR, 'Color', s.Colors(order(k), :), 'LineStyle', s.Lines(order(k)), ...
            'LineWidth', 2, 'DisplayName', label);
    end
end
axis(ax, 'square');
xlim(ax, [0 1]);
ylim(ax, [0 1]);
xlabel(ax, 'False-positive rate');
ylabel(ax, 'True-positive rate');
title(ax, titlePrefix + " mean ROC");
if all([results.MeanROC.NumValidCurves] > 0) && all(arrayfun(@(curve) ...
        isequal(curve.FPR, results.MeanROC(1).FPR) && isequal(curve.TPR, results.MeanROC(1).TPR), results.MeanROC))
    subtitle(ax, 'All four mean curves coincide');
end
grid(ax, 'on');
legend(ax, 'Location', 'southeast');
end
