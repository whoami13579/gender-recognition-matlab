function ax = plotROCCurves(results, ax, presentationNames)
%PLOTROCCURVES Plot precomputed ROC coordinates and a random-ranking reference.
if ~isstruct(results) || ~isvector(results) || isempty(results)
    error('genderRecognition:InvalidEvaluationResult', 'Expected a nonempty vector of evaluation records.');
end
for idx = 1:numel(results)
    validateEvaluationResult(results(idx));
end
if nargin < 2
    ax = axes('Parent', figure('Name', 'ROC curves'));
elseif ~isscalar(ax) || ~isgraphics(ax, 'axes')
    error('genderRecognition:InvalidROCAxes', 'Expected one axes handle.');
end
if nargin < 3
    presentationNames = false;
end
previousNextPlot = ax.NextPlot;
restoreNextPlot = onCleanup(@() set(ax, 'NextPlot', previousNextPlot));
hold(ax, 'on');
plot(ax, [0 1], [0 1], 'k--', 'DisplayName', 'Random ranking');
s = demoPresentation.style();
for idx = 1:numel(results)
    result = results(idx);
    if ~result.ROC.Valid
        warning('genderRecognition:UndefinedROC', 'Skipping %s ROC: %s.', result.Method, result.ROC.Status);
        continue;
    end
    name = upper(replace(result.Method, "-", " + "));
    if result.EvaluationStage == "cross-validation"
        name = name + " fold " + result.FoldNumber;
    end
    method = find(s.Methods == result.Method, 1);
    if isempty(method)
        method = mod(idx - 1, numel(s.Lines)) + 1;
    elseif presentationNames
        name = s.ShortNames(method);
        if result.EvaluationStage == "cross-validation"
            name = name + " fold " + result.FoldNumber;
        end
    end
    styleIndex = method;
    if result.EvaluationStage == "cross-validation"
        styleIndex = mod(result.FoldNumber - 1, numel(s.Lines)) + 1;
    end
    style = s.Lines(styleIndex);
    plot(ax, result.ROC.FPR, result.ROC.TPR, 'LineStyle', style, 'LineWidth', 1.5, ...
        'Color', s.Colors(method, :), 'DisplayName', sprintf('%s (AUC %.3f)', name, result.AUC));
end
xlim(ax, [0 1]);
ylim(ax, [0 1]);
xlabel(ax, 'False-positive rate');
ylabel(ax, 'True-positive rate');
legend(ax, 'Location', 'southeast');
end
