import numpy as np
from scipy.integrate import solve_ivp



m_s = 250        # Sprung mass (kg)
m_u = 40         # Unsprung mass (kg)

k_s = 15000      # Suspension stiffness (N/m)
c_s = 1000       # Suspension damping (Ns/m)
k_t = 200000     # Tire stiffness (N/m)


def road_profile(t, road_type, road_width, road_depth):
    if road_type == "smooth":
        return 0.0
    elif road_type == "pothole":
        return -road_depth * np.exp(-((t-1)**2)/road_width)
    elif road_type == "speed_bump":
        return road_depth * np.sin(5*np.pi*t) if 0 < t < 2 else 0.0
    elif road_type == "crack":
        return road_depth * np.exp(-((t-1)**2)/(road_width*2))
    else: 
        raise ValueError(f"Unknown road type: {road_type}")
    

#system function
def quarter_car(t, x, road_type, road_width, road_depth):
    z_s, z_s_dot, z_u, z_u_dot = x
    z_r = road_profile(t, road_type, road_width, road_depth)

    z_s_ddot = ((-c_s*(z_s_dot - z_u_dot) - k_s*(z_s - z_u))/m_s)
    z_u_ddot = (c_s*(z_s_dot - z_u_dot) + k_s*(z_s - z_u)) - k_t*(z_u - z_r)/m_u
    return [z_s_dot, z_s_ddot, z_u_dot, z_u_ddot]


def extract_features(signal, time):
    
    dt = time[1] - time[0]
    
    # Basic statistics
    mean_val = np.mean(signal)
    std_val = np.std(signal)
    max_val = np.max(signal)
    min_val = np.min(signal)
    rms = np.sqrt(np.mean(signal**2))
    
    # Peak-to-peak amplitude
    peak_to_peak = max_val - min_val
    
    # Dominant frequency via FFT
    fft_vals = np.fft.rfft(signal)
    fft_freq = np.fft.rfftfreq(len(signal), dt)
    
    dominant_freq = fft_freq[np.argmax(np.abs(fft_vals))]
    
    return [
        mean_val,
        std_val,
        max_val,
        min_val,
        rms,
        peak_to_peak,
        dominant_freq
    ]
