function s = style()
%STYLE Shared method identities and visual encoding for experiment figures.
s.Methods = ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp"];
s.Names = ["PCA + Gaussian Bayes", "Fisher LDA + Gaussian Bayes", ...
    "PCA + MLP", "Fisher LDA + MLP"];
s.ShortNames = ["PCA + Bayes", "LDA + Bayes", "PCA + MLP", "LDA + MLP"];
s.Colors = [0.00 0.35 0.64; 0.05 0.48 0.37; 0.78 0.31 0.07; 0.50 0.27 0.64];
s.Lines = ["-", "--", "-.", ":"];
s.Markers = ["o", "s", "^", "d"];
s.Classes = ["Male (0)", "Female (1)"];
end
