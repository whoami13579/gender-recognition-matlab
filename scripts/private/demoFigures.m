function directory = demoFigures(options, baseline, nested, extra)
writeLock = finalInternal.artifactWriteLock(); %#ok<NASGU>
if nargin == 1
    baseline = demoCV("baseline", options);
    nested = demoCV("nested", options);
end
if nargin < 4
    extra = repmat(demoPresentation.page(""), 1, 0);
end
hasBaseline = strlength(baseline.OutputDirectory) > 0;
hasNested = strlength(nested.OutputDirectory) > 0;
hasAttempt = strlength(options.IndependentAttempt) > 0;
assert(hasBaseline || hasNested || hasAttempt || ~isempty(extra), 'genderRecognition:DemoMissingArtifact', ...
    'No plots to generate. Set BaselineRun, NestedRun or IndependentAttempt.');
bundle = [];
if hasAttempt
    bundle = demoModels(options);
end
verifyDemoArtifacts(baseline, nested, bundle, [], options.Verbosity ~= "summary");
if hasAttempt
    independent = demoIndependent(bundle, options, false);
    hasAttempt = independent.Status == "complete";
    assert(hasBaseline || hasNested || hasAttempt, 'genderRecognition:DemoMissingArtifact', ...
        'No completed records are available for plotting.');
end

parent = finalInternal.resolvePath(options.OutputDirectory);
[directory, staging] = finalInternal.newRun(parent, "figures-");
preview = repmat(demoPresentation.page(""), 1, 0);
for run = {baseline, nested}
    current = run{1};
    if strlength(current.OutputDirectory) == 0
        continue
    end
    mode = string(current.Config.Mode);
    if options.Verbosity ~= "summary"
        fprintf('%s, revision %s\nLocal run: %s\n', ...
            current.Context, current.Metadata.RepositoryCommit, current.OutputDirectory);
    end
    plotCrossValidationRun(current, fullfile(staging, mode), options.FoldROC, current.Context);
    if options.ShowFigures
        pages = demoPresentation.evaluationPages(current, current.Context);
        if options.FoldROC
            pages(end+1) = demoPresentation.foldROCPage(current);
        end
        preview = [preview, chartPages(pages, mode)]; %#ok<AGROW>
    end
end
if hasBaseline && hasNested
    context = "Course-profile training";
    if options.TrainingProfile == "general"
        context = "General real training";
    elseif options.Synthetic
        context = "Synthetic fixture";
    end
    plotCrossValidationComparison(baseline, nested, staging, context);
    comparison = demoPresentation.comparisonPages(baseline, nested);
    demoPresentation.exportPages(comparison(2:end), staging);
    if options.ShowFigures
        preview = [preview, chartPages(comparison, "Comparison")];
    end
end
if hasAttempt
    exportTestingRun(independent.OutputDirectory, fullfile(staging, "independent"));
    if options.ShowFigures
        preview = [preview, chartPages(demoPresentation.evaluationPages(independent, "independent"), "Independent")];
    end
end
if ~isempty(extra)
    demoPresentation.exportPages(extra, staging);
    preview = [preview, chartPages(extra, "")];
end
finalInternal.moveArtifact(staging, directory);
clear writeLock
fprintf('Local figures: %s\n', directory);
if options.ShowFigures
    showDemoPages("Experimental figures | preview", preview, options);
end
end

function pages = chartPages(pages, group)
pages = pages(~arrayfun(@(page) isempty(page.Draw), pages));
if group ~= ""
    for k = 1:numel(pages)
        pages(k).Name = group + " | " + pages(k).Name;
    end
end
end
