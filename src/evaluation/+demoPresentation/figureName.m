function name = figureName(titleText)
%FIGURENAME Stable filename for a presentation chart.
name = regexprep(lower(titleText), '[^a-z0-9]+', '-');
name = regexprep(name, '^-|-$', '');
if name == "accuracy-and-auc"
    name = "accuracy-auc";
end
end
