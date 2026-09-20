function [r_task r_basline] = func_neuron_pair_corr(spk_times1, spk_times2)

    if size(spk_times1,1)~=size(spk_times2,1)
        error('trial numbers not matched')
    end

    
    spk_count_task = [];
    spk_count_baseline = [];
    for i_trial = 1:size(spk_times1,1)
        
        spkT1 = spk_times1{i_trial,1};
        spkT2 = spk_times2{i_trial,1};
        
        [PSTH_1] = hist(spkT1,-2.6:0.1:2);
        [PSTH_2] = hist(spkT2,-2.6:0.1:2);
        
        % discard cummulated bins at the edges
        PSTH_1 = PSTH_1(2:end-1);
        PSTH_2 = PSTH_2(2:end-1);
        
        spk_count_task = cat(1,spk_count_task, [PSTH_1' PSTH_2']);
        
        
        [PSTH_1] = hist(spkT1,-3.1:0.1:-2.6);
        [PSTH_2] = hist(spkT2,-3.1:0.1:-2.6);
        PSTH_1 = PSTH_1(2:end-1);
        PSTH_2 = PSTH_2(2:end-1);
        
        spk_count_baseline = cat(1,spk_count_baseline, [PSTH_1' PSTH_2']);
        
        
        
    end
    
    %spk_count_task(sum(spk_count_task,2)==0,:)=[];
    %spk_count_baseline(sum(spk_count_baseline,2)==0,:)=[];
    %
    %     figure
    %     subplot(1,2,1);
    %     plot(spk_count_task(:,1), spk_count_task(:,2),'o')
    %     subplot(1,2,2);
    %     plot(spk_count_baseline(:,1), spk_count_baseline(:,2),'o')

    % a threshold criteria on the # of trials?
    
    r_task = corr(spk_count_task(:,1), spk_count_task(:,2));
    r_basline = corr(spk_count_baseline(:,1), spk_count_baseline(:,2));

    
    
    
return