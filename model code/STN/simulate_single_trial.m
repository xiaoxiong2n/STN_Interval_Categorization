function [FR_total, choice, outcome, FR_offest, FR_sensitivity] = simulate_single_trial(times, interval, f_tick, A_cue, FR_action_peak, lambda_action, sigma_noise, FR_baseline, T_threshold)
    T_cue = interval;
    idx_T_cue1 = find(times >= 0, 1, 'first');
    idx_T_cue2 = find(times >= T_cue, 1, 'first');

    A_t = zeros(size(times));
    A_t(idx_T_cue1:idx_T_cue2) = f_tick;
    A_t = cumsum(A_t);
    
    FR_sensitivity = (idx_T_cue2 - idx_T_cue1)*f_tick*0.2;

    evt = zeros(size(times));
    evt(idx_T_cue1) = 1;

    K_cue = get_temporal_kernel(evt);
    FR_cue = A_cue * K_cue;
    
     % noise = sigma_noise * randn(size(times));
    
    noise_floor = 0.2;
    elapsed_time = max(times, 0);
    noise_sd = sigma_noise .* (noise_floor + elapsed_time);
    noise = noise_sd .* randn(1, numel(times));

    FR_total = FR_baseline + A_t + FR_cue + noise;

    delta_T_action = rand() * (0.7 - 0.4) + 0.4;
    T_action = T_cue + delta_T_action;

    FR_action = zeros(size(times));
    idx_T_action = find(times >= T_action, 1, 'first');

    FR_action(idx_T_cue2:idx_T_action) = ((FR_action_peak - FR_total(idx_T_cue2)) / (T_action - T_cue)) * (times(idx_T_cue2:idx_T_action) - T_cue);
    FR_action(idx_T_action+1:end) = FR_action_peak * exp(-lambda_action * (times(idx_T_action+1:end) - T_action));   

    FR_total(idx_T_action+1:end) = 0;
    FR_total = FR_total + FR_action;
    
    FR_offest = FR_total(idx_T_cue2-1);

    if FR_total(idx_T_cue2-1) >= T_threshold
        choice = 1;
    else
        choice = 0;
    end

    outcome = (choice == 1 && interval > 1.5) || (choice == 0 && interval < 1.5);
end

function cue_conv = get_temporal_kernel(evt_t, bin_shift)
    if nargin < 2
        bin_shift = 0;
    end
    cue_spline = [0.0, 0.026131999, 0.094906174, 0.191889786, 0.302650102, 0.412754384, 0.507769896, 0.573263903, 0.596464253,...
                  0.579052032, 0.530150204, 0.458943239, 0.374615605, 0.286351771, 0.203336203, 0.13450736, 0.083145407,...
                  0.046872224, 0.023063676, 0.009095631, 0.002343953, 0.000184509, zeros(1,8)];

    w = conv(evt_t, cue_spline);
    cue_conv = w(bin_shift + 1:length(evt_t) + bin_shift);
end