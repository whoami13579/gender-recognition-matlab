function s = style(methods)
%STYLE Shared method identities and visual encoding for experiment figures.
s.Methods = ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp"];
s.Names = ["PCA + Gaussian Bayes", "Fisher LDA + Gaussian Bayes", ...
    "PCA + MLP", "Fisher LDA + MLP"];
s.ShortNames = ["PCA + Bayes", "LDA + Bayes", "PCA + MLP", "LDA + MLP"];
s.Colors = [0.00 0.35 0.64; 0.05 0.48 0.37; 0.78 0.31 0.07; 0.50 0.27 0.64];
s.Lines = ["-", "--", "-.", ":"];
s.Markers = ["o", "s", "^", "d"];
s.Classes = ["Male (0)", "Female (1)"];
if nargin == 0
    return
end
[known, indices] = ismember(methods, s.Methods);
names = upper(replace(methods, "-", " + "));
short = names;
colors = lines(numel(methods));
names(known) = s.Names(indices(known));
short(known) = s.ShortNames(indices(known));
colors(known, :) = s.Colors(indices(known), :);
variants = mod(0:numel(methods)-1, numel(s.Lines)) + 1;
variants(known) = indices(known);
s.Methods = methods;
s.Names = names;
s.ShortNames = short;
s.Colors = colors;
s.Lines = s.Lines(variants);
s.Markers = s.Markers(variants);
end
