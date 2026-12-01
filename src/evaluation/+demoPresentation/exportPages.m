function exportPages(pages, directory)
%EXPORTPAGES Export all chart pages and skip pages containing only tables.
[ok, message] = mkdir(directory);
assert(ok, 'genderRecognition:CVExportFailed', '%s', message);
for p = pages
    if ~isempty(p.Draw)
        demoPresentation.exportPage(p, directory, demoPresentation.figureName(p.Name));
    end
end
end
