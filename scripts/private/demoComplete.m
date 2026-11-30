function demo = demoComplete(baseline, nested, model, options, pickImage, showIndependent, interactive)
if nargin < 7
    interactive = true;
end
verifyDemoArtifacts(baseline, nested, model.Info);
fprintf('\nPart A — Experimental results (training-side cross-validation)\n');
showDemoCV(baseline, "baseline", options.FoldDetails);
showDemoCV(nested, "nested", options.FoldDetails);
if options.ShowFigures
    fig = figure('Name', 'Training-side mean ROC curves', 'NumberTitle', 'off');
    layout = tiledlayout(fig, 1, 2);
    plotCrossValidationMeanROC(baseline, nexttile(layout), baseline.Context);
    plotCrossValidationMeanROC(nested, nexttile(layout), nested.Context);
end
fprintf('\nPart B — Verified final models\n');
showDemoModels(model.Info, model.Pipelines, true);
demo = struct('Baseline', baseline, 'Nested', nested, 'Final', model.Info);

fprintf('\nPart C — Optional local image demonstration\n');
try
    options.ImagePath = pickImage();
    if options.ImagePath ~= ""
        demo.Prediction = demoImage(model.Pipelines, options);
    end
catch cause
    if ~interactive
        rethrow(cause);
    end
    fprintf(2, 'Image demonstration failed: %s [%s]\n', cause.message, cause.identifier);
end

fprintf('\nPart D — Independent testing\n');
demo.Independent = showIndependent();
end
