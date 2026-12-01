function plotCrossValidationComparison(baseline, nested, directory, context)
%PLOTCROSSVALIDATIONCOMPARISON Export the same grouped view used in the demo.
arguments
    baseline struct
    nested struct
    directory
    context (1,1) string = ""
end
pages = demoPresentation.comparisonPages(baseline, nested, context);
[ok, message] = mkdir(directory);
assert(ok, 'genderRecognition:CVExportFailed', '%s', message);
demoPresentation.exportPage(pages(1), directory, "baseline-vs-nested");
end
