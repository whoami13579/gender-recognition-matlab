function [stage, title, folder] = testScope(mode, synthetic)
%TESTSCOPE Keep the selected mode, record stage, and storage scope aligned.
switch mode
    case "official"
        stage = "independent-test";
        folder = stage;
        title = "Official independent testing";
        if synthetic
            stage = "synthetic";
            title = "Synthetic independent testing";
        end
    case "general"
        stage = "general-evaluation";
        folder = stage;
        title = "General evaluation";
    case "retrospective"
        stage = "retrospective-validation";
        folder = stage;
        title = "Retrospective held-out validation";
    otherwise
        error('genderRecognition:FinalArtifactInvalid', 'Unknown testing evaluation mode.');
end
end
