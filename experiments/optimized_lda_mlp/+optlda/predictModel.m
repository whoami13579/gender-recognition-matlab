function [yPred, logits, ldaScores] = predictModel(model, X)
%PREDICTMODEL Labels (score > frozen threshold) and female-class logits.
%   X is preprocessed with model.Configuration.Preprocessing. No labels are
%   used. Use optlda.predictImages for raw images.
ldaScores = optlda.projectFeatures(model.Representation, X);
logits = optlda.mlpLogits(model.MLP, ldaScores);
yPred = double(logits > model.ThresholdLogit);
end
