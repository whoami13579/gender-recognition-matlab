function Z = projectFeatures(rep, X)
%PROJECTFEATURES Apply a fitted representation's scaling and LDA direction.
if rep.Normalization.Mode == "pixel-zscore"
    X = (X - rep.Normalization.Mean) ./ rep.Normalization.Scale;
end
Z = transformLDA(rep.LDA, X);
end
