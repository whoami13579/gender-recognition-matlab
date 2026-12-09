function guard = artifactWriteLock(scope)
% Writers publish individual artifacts under the original exclusive lock.
arguments
    scope (1,1) string {mustBeMember(scope, ["publication","pipeline","maintenance"])} = "publication"
end
path = fullfile(finalInternal.root(), ".results-write.lock");
if scope ~= "publication"
    % A pipeline may publish many times. Keep its dependencies available between stages.
    path = fullfile(finalInternal.root(), ".full-pipeline.lock");
end
finalInternal.safeArtifactPath(path);
file = java.io.RandomAccessFile(char(path), 'rw');
try
    lock = file.getChannel().tryLock(int64(0), intmax('int64'), scope == "pipeline");
    assert(~isempty(lock), 'The lock is held by another MATLAB session.');
catch cause
    file.close();
    error('genderRecognition:ResultsBusy', 'Another artifact operation is active: %s', cause.message);
end
guard = onCleanup(@() file.close());
end
