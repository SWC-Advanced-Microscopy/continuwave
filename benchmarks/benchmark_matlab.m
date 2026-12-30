function benchmark_matlab(dataFolder, nRepeats)
    % Time the MATLAB wavefront calculation on each benchmark case and save its results
    %
    % benchmark_matlab(dataFolder, nRepeats)
    %
    % Needs https://github.com/SWC-Advanced-Microscopy/diffuserwavefrontsensor on the path.
    % Uses the real diffusersensor class with its default settings and no camera. The time of
    % imregdemons is also measured alone. Results are saved as matlab_<case>.mat in dataFolder.

    if nargin<2
        nRepeats = 5;
    end

    d = diffusersensor('demo');
    cleaner = onCleanup(@() delete(d));

    cases = [dir(fullfile(dataFolder,'real_*.mat')); dir(fullfile(dataFolder,'synthetic_*.mat'))];
    for ii = 1:length(cases)
        data = load(fullfile(dataFolder,cases(ii).name));
        d.refImage = data.refImage;
        d.testImage = data.testImage;
        smallTest = imresize(data.testImage,d.frameDownscaleFactor);
        smallRef = imresize(data.refImage,d.frameDownscaleFactor);

        evalc('d.calcPhase'); % Warm up. evalc silences the progress messages
        totalTime = zeros(1,nRepeats);
        demonsTime = zeros(1,nRepeats);
        for jj = 1:nRepeats
            t = tic;
            evalc('d.calcPhase');
            totalTime(jj) = toc(t);

            t = tic;
            fullGradients = imregdemons(smallTest,smallRef,[10,10,10], ...
                'AccumulatedFieldSmoothing',3,'PyramidLevels',3,'DisplayWaitbar',false);
            demonsTime(jj) = toc(t);
        end

        fprintf('%-20s total %6.1f ms   imregdemons %6.1f ms\n', cases(ii).name, ...
            median(totalTime)*1E3, median(demonsTime)*1E3)

        result.totalTime = totalTime;
        result.demonsTime = demonsTime;
        result.fullGradients = fullGradients;
        result.phaseImage = d.phaseImage;
        result.zernCoefs = d.zernCoefs;
        result.zernNames = d.zernNames;
        save(fullfile(dataFolder,['matlab_',cases(ii).name]),'-struct','result')
    end
end
