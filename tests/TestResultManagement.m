classdef TestResultManagement < matlab.unittest.TestCase
    properties
        Root
        Output
    end

    methods (TestMethodSetup)
        function makeWorkspace(testCase)
            fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            testCase.Root = string(fixture.Folder);
            testCase.Output = fullfile(testCase.Root, "output");
        end
    end

    methods (Test)
        function managesPipelineJournalsAndPreservesUnknownFiles(testCase)
            run = fullfile(testCase.Output, "demo", "full-pipeline", "run-fixture");
            mixed = fullfile(testCase.Output, "demo", "full-pipeline", "run-mixed");
            for path = [run, mixed]
                diagnostic = fullfile(path, "features", "diagnostics", "pca-fixture");
                mkdir(diagnostic);
                writelines("{}", fullfile(path, "pipeline-manifest.json"));
                writelines("{}", fullfile(diagnostic, "diagnostic.json"));
            end
            note = fullfile(mixed, "features", "notes.txt");
            writelines("keep", note);
            preview = testCase.manage();
            testCase.verifyEqual([preview.Runs.Type], "Full pipeline");
            testCase.verifyEqual([preview.Runs.State], "Corrupt");
            testCase.verifyTrue(any(contains(preview.Unknown, "notes.txt")));
            guard = finalInternal.artifactWriteLock("pipeline");
            testCase.verifyError(@() testCase.manage("archive", Confirmation="ARCHIVE"), 'genderRecognition:ResultsBusy');
            clear guard
            archived = testCase.manage("archive", Confirmation="ARCHIVE");
            testCase.verifyTrue(archived.Changed);
            testCase.verifyFalse(isfolder(run));
            testCase.verifyTrue(isfile(note));
            [~, name] = fileparts(archived.Archive);
            testCase.manage("restore", Archive=name, Confirmation="RESTORE");
            testCase.verifyTrue(isfile(fullfile(run, "pipeline-manifest.json")));
        end

        function managesDashboardAndComparisonExports(testCase)
            summary = "demo/figures-fixture";
            comparison = "cross-validation/comparison";
            mixed = "demo/cross-validation/comparison";
            privateFile = fullfile(testCase.Output, mixed, "notes.pdf");
            for directory = [summary, comparison, mixed]
                mkdir(fullfile(testCase.Output, directory));
                name = "baseline-vs-nested";
                if directory == summary
                    name = "verified-experiment-summary";
                end
                for extension = [".png", ".pdf"]
                    writelines("synthetic export", fullfile(testCase.Output, directory, name + extension));
                end
            end
            writelines("keep", privateFile);
            preview = testCase.manage();
            testCase.verifyEqual(sort([preview.Runs.Path]), sort([summary, comparison]));
            testCase.verifyTrue(any(contains(preview.Unknown, "notes.pdf")));
            testCase.verifyFalse(testCase.manage("clean-incompatible", Confirmation="ARCHIVE").Changed);
            archived = testCase.manage("archive", Confirmation="ARCHIVE");
            testCase.verifyFalse(isfolder(fullfile(testCase.Output, summary)));
            testCase.verifyFalse(isfolder(fullfile(testCase.Output, comparison)));
            testCase.verifyTrue(isfile(privateFile));
            [~, name] = fileparts(archived.Archive);
            restored = testCase.manage("restore", Archive=name, Confirmation="RESTORE");
            testCase.verifyTrue(restored.Changed);
            testCase.verifyTrue(isfile(fullfile(testCase.Output, summary, "verified-experiment-summary.pdf")));
            testCase.verifyTrue(isfile(fullfile(testCase.Output, comparison, "baseline-vs-nested.png")));
        end

        function emptyAndMissingOutputsStayReadOnly(testCase)
            report = testCase.manage();
            testCase.verifyEmpty(report.Runs);
            testCase.verifyFalse(isfolder(testCase.Output));
            testCase.verifyFalse(isfolder(report.ArchiveDirectory));
            mkdir(testCase.Output);
            report = testCase.manage("clean-incompatible", Confirmation="ARCHIVE");
            testCase.verifyEmpty(report.Runs);
            testCase.verifyTrue(isfolder(testCase.Output));
            testCase.verifyFalse(isfolder(report.ArchiveDirectory));
        end

        function directManagementClosesBothDashboardsOnlyAfterConfirmation(testCase)
            testCase.assumeTrue(usejava('awt'), "Figure creation requires graphical support.");
            run = fullfile(testCase.Output, "general-evaluation", "attempt-fixture.incomplete");
            mkdir(run);
            writelines("{}", fullfile(run, "test-metadata.json"));
            unrelated = uifigure('Visible', 'off', 'Tag', 'gender-recognition-testing-dashboard-example');
            testCase.addTeardown(@() delete(unrelated(isgraphics(unrelated))));

            dashboards = openDashboards();
            testCase.verifyFalse(testCase.manage().Changed);
            testCase.verifyFalse(testCase.manage("archive", Interactive=true, MenuInput=@(~) "cancel").Changed);
            testCase.verifyTrue(all(isgraphics(dashboards)));
            testCase.verifyTrue(isfolder(run));
            archived = testCase.manage("archive", Confirmation="ARCHIVE");
            testCase.assertTrue(archived.Changed);
            testCase.verifyFalse(any(isgraphics(dashboards)));
            testCase.verifyFalse(isfolder(run));

            dashboards = openDashboards();
            [~, archive] = fileparts(archived.Archive);
            restored = testCase.manage("restore", Archive=archive, Confirmation="RESTORE");
            testCase.assertTrue(restored.Changed);
            testCase.verifyFalse(any(isgraphics(dashboards)));
            testCase.verifyTrue(isfolder(run));

            dashboards = openDashboards();
            deleted = testCase.manage("delete", Confirmation="DELETE");
            testCase.assertTrue(deleted.Changed);
            testCase.verifyFalse(any(isgraphics(dashboards)));
            testCase.verifyFalse(isfolder(run));
            testCase.verifyTrue(isgraphics(unrelated));

            function windows = openDashboards()
                windows = [uifigure('Visible', 'off', 'Tag', 'gender-recognition-dashboard'), ...
                    uifigure('Visible', 'off', 'Tag', 'gender-recognition-testing-dashboard')];
                testCase.addTeardown(@() delete(windows(isgraphics(windows))));
            end
        end

        function archiveRestoreAndRetainUnknown(testCase)
            run = testCase.makeRun("diagnostics/pca-fixture");
            incomplete = testCase.makeRun("demo/diagnostics/pca-pending.incomplete");
            mixed = testCase.makeRun("diagnostics/pca-private");
            extra = fullfile(mixed, "private.txt");
            writelines("keep", extra);
            preview = testCase.manage();
            testCase.verifyEqual(sort([preview.Runs.State]), ["Corrupt", "Incomplete"]);
            testCase.verifyTrue(any(contains(preview.Unknown, "private.txt")));
            testCase.verifyFalse(testCase.manage("archive").Changed);

            report = testCase.manage("archive", Confirmation="ARCHIVE");
            testCase.verifyTrue(report.Changed);
            testCase.verifyFalse(isfolder(run));
            testCase.verifyFalse(isfolder(incomplete));
            testCase.verifyTrue(isfile(extra));
            manifest = jsondecode(fileread(fullfile(report.Archive, "manifest.json")));
            testCase.verifyTrue(manifest.Complete);
            testCase.verifyEqual(manifest.FileCount, 2);
            testCase.verifyEqual(string(manifest.Runs(1).Files.SHA256), finalInternal.checksum( ...
                fullfile(report.Archive, "results", manifest.Runs(1).Path, "diagnostic.json"), true));
            [~, name] = fileparts(report.Archive);
            testCase.verifyFalse(testCase.manage("restore", Archive=name).Changed);
            restored = testCase.manage("restore", Archive=name, Confirmation="RESTORE");
            testCase.verifyTrue(restored.Changed);
            testCase.verifyTrue(isfolder(incomplete));
            testCase.verifyEqual(strip(string(fileread(fullfile(run, "diagnostic.json")))), "{}");
            testCase.verifyError(@() testCase.manage("restore", Archive=name, Confirmation="RESTORE"), ...
                "genderRecognition:ResultsRestoreConflict");
            second = testCase.manage("archive", Confirmation="ARCHIVE");
            testCase.verifyNotEqual(second.Archive, report.Archive);
            bad = fullfile(report.Archive, "results", "diagnostics", "pca-fixture", "diagnostic.json");
            writelines("tampered", bad);
            testCase.verifyError(@() testCase.manage("restore", Archive=name, Confirmation="RESTORE"), ...
                "genderRecognition:InvalidResultsArchive");
            testCase.verifyFalse(isfolder(run));
        end

        function archiveFailurePreservesSource(testCase)
            run = testCase.makeRun("diagnostics/pca-fixture");
            preview = testCase.manage();
            writelines("occupied", preview.ArchiveDirectory);
            testCase.verifyError(@() testCase.manage("archive", Confirmation="ARCHIVE"), ...
                "genderRecognition:UnsafeResultsPath");
            testCase.verifyTrue(isfile(fullfile(run, "diagnostic.json")));
        end

        function deleteRequiresExactTextAndPreservesBackups(testCase)
            testCase.makeRun("diagnostics/pca-fixture");
            backup = testCase.manage("archive", Confirmation="ARCHIVE");
            run = testCase.makeRun("diagnostics/pca-fixture");
            for response = ["", "delete", " DELETE ", "cancel"]
                report = testCase.manage("delete", Interactive=true, MenuInput=@(~) response);
                testCase.verifyFalse(report.Changed);
                testCase.verifyTrue(isfolder(run));
            end
            deleted = testCase.manage("delete", Confirmation="DELETE");
            testCase.verifyTrue(deleted.Changed);
            testCase.verifyFalse(isfolder(run));
            testCase.verifyTrue(isfile(fullfile(backup.Archive, "manifest.json")));
        end

        function refusesActiveOrChangedSources(testCase)
            run = testCase.makeRun("diagnostics/pca-fixture.incomplete");
            hold = finalInternal.artifactWriteLock();
            testCase.verifyError(@() testCase.manage("archive", Confirmation="ARCHIVE"), ...
                "genderRecognition:ResultsBusy");
            clear hold
            testCase.verifyError(@() testCase.manage("archive", Interactive=true, MenuInput=@replaceFile), ...
                "genderRecognition:ResultsChanged");
            testCase.verifyEqual(strip(string(fileread(fullfile(run, "diagnostic.json")))), "changed");

            function response = replaceFile(~)
                writelines("changed", fullfile(run, "diagnostic.json"));
                response = "ARCHIVE";
            end
        end

        function refusesProtectedOrAliasedPaths(testCase)
            root = string(finalInternal.root());
            home = string(java.lang.System.getProperty('user.home'));
            volume = string(java.io.File(char(root)).toPath().getRoot().toString());
            for path = [root, home, volume, fullfile(root, "TRAIN"), fullfile(root, "src"), ...
                    fullfile(root, ".git"), fullfile(testCase.Root, "..", "other")]
                testCase.verifyError(@() reset_results(OutputDirectory=path), ...
                    "genderRecognition:UnsafeResultsPath");
            end
            testCase.verifyError(@() reset_results(OutputDirectory=testCase.Output, ...
                TrainingPath=fullfile(testCase.Output, "images")), "genderRecognition:UnsafeResultsPath");
            testCase.verifyError(@() reset_results(OutputDirectory=testCase.Output, ...
                TestingPath=testCase.Root), "genderRecognition:UnsafeResultsPath");
        end

        function junctionAndSymbolicLinkCannotReachTarget(testCase)
            target = fullfile(testCase.Root, "private");
            mkdir(target);
            marker = fullfile(target, "diagnostic.json");
            writelines("private", marker);
            for kind = ["junction", "symlink"]
                if ~ispc && kind == "junction"
                    continue
                end
                linked = fullfile(testCase.Root, "alias-" + kind);
                if ispc
                    flag = "/D";
                    if kind == "junction"
                        flag = "/J";
                    end
                    [status, message] = system(sprintf('mklink %s "%s" "%s"', flag, linked, target));
                else
                    [status, message] = system(sprintf('ln -s "%s" "%s"', target, linked));
                end
                if status ~= 0 && ispc && kind == "symlink"
                    fprintf('Windows symlink not available: %s\n', message);
                    continue
                end
                testCase.assertEqual(status, 0, string(message));
                testCase.addTeardown(@() deleteLink(linked));
                testCase.verifyError(@() reset_results(OutputDirectory=linked), ...
                    "genderRecognition:UnsafeResultsPath");
                parent = fullfile(testCase.Output, "diagnostics");
                if ~isfolder(parent)
                    mkdir(parent);
                end
                managedLink = fullfile(parent, "pca-" + kind);
                if ispc
                    [status, message] = system(sprintf('mklink %s "%s" "%s"', flag, managedLink, target));
                else
                    [status, message] = system(sprintf('ln -s "%s" "%s"', target, managedLink));
                end
                testCase.assertEqual(status, 0, string(message));
                testCase.addTeardown(@() deleteLink(managedLink));
                report = testCase.manage("archive", Confirmation="ARCHIVE");
                testCase.verifyFalse(report.Changed);
                testCase.verifyTrue(any(contains(report.Unknown, "pca-" + kind)));
            end
            testCase.verifyEqual(strip(string(fileread(marker))), "private");
        end
    end

    methods (Access=private)
        function run = makeRun(testCase, relative)
            run = fullfile(testCase.Output, relative);
            mkdir(run);
            writelines("{}", fullfile(run, "diagnostic.json"));
        end

        function report = manage(testCase, varargin)
            args = varargin;
            action = "preview";
            if ~isempty(args)
                action = args{1};
                args(1) = [];
            end
            report = reset_results(action, args{:}, OutputDirectory=testCase.Output, ...
                TrainingPath=fullfile(testCase.Root, "missing-training"), ...
                TestingPath=fullfile(testCase.Root, "missing-testing"), Synthetic=true);
        end
    end
end

function deleteLink(path)
file = java.io.File(char(path));
java.nio.file.Files.deleteIfExists(file.toPath());
end
