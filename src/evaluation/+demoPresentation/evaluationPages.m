function pages = evaluationPages(run, kind)
%EVALUATIONPAGES Prepare chart and table views from already verified records.
if kind == "independent"
    pages = independentPages(run);
    return
end
if isempty(run) || strlength(run.OutputDirectory) == 0
    pages = demoPresentation.page("Unavailable", [0 0], [], "Check options 5 and 6 for completed CV runs.");
    return
end
s = run.Summary;
matrices = zeros(2, 2, height(s));
for k = 1:height(s)
    matrices(:, :, k) = [s.TN(k), s.FP(k); s.FN(k), s.TP(k)];
end
style = demoPresentation.style();
metrics = table(style.Names.', 100*s.MeanAccuracy, 100*s.StdAccuracy, s.MeanAUC, s.StdAUC, ...
    'VariableNames', {'Method','Accuracy (%)','Accuracy SD (pp)','AUC','AUC SD'});
scopes = ["Classifier", "Full pipeline"];
fit = 1000 * [s.MeanMedianClassifierFitSeconds, s.MeanMedianPipelineFitSeconds];
fitSD = 1000 * [s.StdMedianClassifierFitSeconds, s.StdMedianPipelineFitSeconds];
infer = 1000 * [s.MeanMedianClassifierInferenceSeconds, s.MeanMedianPipelineInferenceSeconds];
inferSD = 1000 * [s.StdMedianClassifierInferenceSeconds, s.StdMedianPipelineInferenceSeconds];
[stage, source] = demoPresentation.cvProvenance(run, kind);
batch = strjoin(string(unique([run.Records.NumEvaluationSamples])), ', ');
pages = [demoPresentation.page("Accuracy and AUC", [1 2], @drawMetrics, ...
    "Unweighted outer-fold means and sample SD. Accuracy SD is in percentage points.", metrics), ...
    demoPresentation.page("Mean ROC", [1 1], @(ax) plotCrossValidationMeanROC(run, ax, stage), ...
    "Mean curve area and mean fold AUC are different summaries. Coincident curves retain their measured coordinates."), ...
    demoPresentation.page("Confusion matrices", [2 2], @(ax) demoPresentation.confusion(ax, matrices), ...
    "Raw counts summed across outer validation folds. Class order is Male (0), Female (1)."), ...
    demoPresentation.page("Fold performance", [1 2], @drawFolds, ...
    "Each point is one held-out outer fold."), ...
    demoPresentation.page("Computational cost", [1 2], @drawCosts, ...
    "Mean and sample SD of outer-fold median times. In-memory inference batch size(s): " + batch + " images.")];
pages = demoPresentation.withProvenance(pages, stage, source);
pages(end+1) = demoPresentation.cvComplexityPage(run);

    function drawMetrics(ax)
        demoPresentation.methodBars(ax(1), 100*s.MeanAccuracy, "Accuracy (%)", [0 100], [], 100*s.StdAccuracy);
        demoPresentation.methodBars(ax(2), s.MeanAUC, "AUC", [0 1], [], s.StdAUC);
    end
    function drawFolds(ax)
        foldPlot(ax(1), 100*s.FoldAccuracy, "Accuracy (%)", [0 100]);
        foldPlot(ax(2), s.FoldAUC, "AUC", [0 1]);
    end
    function drawCosts(ax)
        demoPresentation.methodBars(ax(1), fit, "Fit (ms)", [], scopes, fitSD);
        demoPresentation.methodBars(ax(2), infer, "Batch inference (ms)", [], scopes, inferSD);
    end
end

function foldPlot(ax, values, label, limits)
style = demoPresentation.style();
hold(ax, 'on');
for k = 1:4
    plot(ax, 1:size(values,2), values(k,:), 'Color', style.Colors(k,:), ...
        'LineStyle', style.Lines(k), 'Marker', style.Markers(k), ...
        'LineWidth', 1.8, 'DisplayName', style.ShortNames(k));
end
xticks(ax, 1:size(values,2));
xlabel(ax, 'Outer validation fold');
ylim(ax, limits);
title(ax, label);
grid(ax, 'on');
legend(ax, 'Location', 'southoutside', 'NumColumns', 2);
end

function pages = independentPages(run)
if isempty(run) || run.Status ~= "complete"
    status = "Unavailable — check options 11 and 12.";
    if ~isempty(run)
        label = upper(extractBefore(run.Status, 2)) + extractAfter(run.Status, 1);
        if run.Status == "ready"
            label = "Pending";
        end
        status = run.Context + " | " + label + newline + ...
            "Use option 11 to check availability or option 12 to select a completed evaluation.";
    end
    pages = demoPresentation.page("Evaluation status", [0 0], [], status);
    return
end
r = run.Records;
style = demoPresentation.style();
assert(isequal([r.Method], style.Methods));
matrix = reshape([r.ConfusionMatrix], 2, 2, []);
times = [run.Summary.ClassifierBatchMs, run.Summary.PipelineBatchMs];
metrics = run.Summary;
metrics.Method = style.Names.';
[stage, provenance] = demoPresentation.independentProvenance(run.OfficialEvaluation, ...
    run.NumEvaluationSamples, r(1).EvaluationStage == "retrospective-validation");
if run.CompletedUTC ~= ""
    provenance = provenance + " | " + run.CompletedUTC;
end
pages = [demoPresentation.page("Accuracy and AUC", [1 2], @drawMetrics, "Metrics over the evaluation set.", metrics), ...
    demoPresentation.page("ROC", [1 1], @drawROC, "ROC over the evaluation set."), ...
    demoPresentation.page("Confusion matrices", [2 2], @(ax) demoPresentation.confusion(ax, matrix), ...
    "Raw counts. Class order is Male (0), Female (1)."), ...
    demoPresentation.page("Inference time", [1 1], @(ax) demoPresentation.methodBars(ax, times, ...
    "Median in-memory inference (ms per batch)", [], ["Classifier", "Full pipeline"]), ...
    "In-memory batch size: " + run.NumEvaluationSamples + " images."), ...
    demoPresentation.page("Provenance", [0 0], [], ["Frozen model revision: " + run.TrainingRevision; ...
    "Recorded testing directory: " + run.TestingPath; "Saved attempt: " + run.OutputDirectory])];
pages = demoPresentation.withProvenance(pages, stage, [stage; provenance]);

    function drawMetrics(ax)
        demoPresentation.methodBars(ax(1), 100*[r.Accuracy].', "Accuracy (%)", [0 100]);
        demoPresentation.methodBars(ax(2), [r.AUC].', "AUC", [0 1]);
    end
    function drawROC(ax)
        plotROCCurves(r, ax, true);
        title(ax, stage + " ROC");
        for k = 1:numel(r)-1
            for j = k+1:numel(r)
                if isequal(rocCorners(r(k).ROC), rocCorners(r(j).ROC))
                    subtitle(ax, 'Some or all measured curves coincide');
                end
            end
        end
        grid(ax, 'on');
    end
end

function points = rocCorners(roc)
points = [roc.FPR(:), roc.TPR(:)];
steps = diff(points);
turn = steps(1:end-1,1).*steps(2:end,2) - steps(1:end-1,2).*steps(2:end,1);
if ~isempty(points)
    points = points([true; abs(turn) > 8*eps; true], :);
end
end
