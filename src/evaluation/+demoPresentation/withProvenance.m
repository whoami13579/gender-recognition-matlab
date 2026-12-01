function pages = withProvenance(pages, stage, source)
%WITHPROVENANCE Carry verified context from a page into its standalone export.
for k = 1:numel(pages)
    pages(k).ExportTitle = stage + " - " + pages(k).Name;
    pages(k).Note = [source(:); pages(k).Note(:)];
end
end
