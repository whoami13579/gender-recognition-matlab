function folders = runFolders(runDirectory)
%RUNFOLDERS Standard subdirectories of one run (created if missing).
names = ["configuration", "search", "crossValidation", "ablation", "finalModel", ...
    "testing", "figures", "reports", "logs", "checkpoints"];
paths = ["configuration", "search", "cross-validation", "ablation", "final-model", ...
    "testing", "figures", "reports", "logs", "checkpoints"];
folders = struct('root', string(runDirectory));
for k = 1:numel(names)
    folders.(names(k)) = fullfile(string(runDirectory), paths(k));
    if ~isfolder(folders.(names(k)))
        mkdir(folders.(names(k)));
    end
end
end
