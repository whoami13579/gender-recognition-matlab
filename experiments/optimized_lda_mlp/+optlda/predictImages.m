function [yPred, logits, ldaScores] = predictImages(model, images)
%PREDICTIMAGES Apply a frozen model's preprocessing and prediction to images.
X = optlda.preprocess(images, model.Configuration.Preprocessing);
[yPred, logits, ldaScores] = optlda.predictModel(model, X);
end
