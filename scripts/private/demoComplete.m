function demo = demoComplete(baseline, nested, model, options, pickImage, showIndependent, interactive, environment)
verifyDemoArtifacts(baseline, nested, model.Info, [], options.Verbosity ~= "summary");
fprintf('\nPart A — Experimental results (training-side cross-validation)\n');
foldDetails = options.FoldDetails || (interactive && options.Verbosity ~= "summary");
showDemoCV(baseline, "baseline", foldDetails, options.Verbosity);
showDemoCV(nested, "nested", foldDetails, options.Verbosity);
if foldDetails && options.Verbosity ~= "summary"
    demoSearchPages(nested, options.Verbosity, true);
end
fprintf('\nPart B — Verified final models\n');
showDemoModels(model.Info, model.Pipelines, true, options.Verbosity);
demo = struct('Baseline', baseline, 'Nested', nested, 'Final', model.Info);

if options.ShowFigures
    initial = cell(1, 3);
    if options.ImagePath ~= ""
        try
            preview = options;
            preview.ShowFigures = false;
            [initial{:}] = demoImage(model.Pipelines, preview);
            demo.Prediction = initial{1};
        catch cause
            if ~interactive
                rethrow(cause);
            end
            fprintf(2, 'Image demonstration failed: %s [%s]\n', cause.message, cause.identifier);
        end
    end
    demo.Independent = showIndependent();
    demoDashboard(demo, model.Pipelines, options, environment, initial);
    fprintf('Dashboard available: Gender Recognition | Experiment Results. Use the Single Image Prediction tab to choose a local image.\n');
    return
end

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
