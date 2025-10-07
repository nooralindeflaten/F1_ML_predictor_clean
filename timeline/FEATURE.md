# Cell 14
## Func Explore cache 
⚠️ Not a clean DataFrame: 'dict' object has no attribute 'shape'
Trying to load as raw pickle...
✅ Loaded raw object of type <class 'dict'>
Keys:
['version', 'data']


# Cell 15
###
⚠️ 'data' is type <class 'tuple'>
(                       Time Driver                LapTime  NumberOfLaps  \
0    0 days 02:06:32.391000     16                    NaT             1   
1    0 days 02:08:57.370000     16 0 days 00:02:24.979000             2   
2    0 days 02:10:40.588000     16 0 days 00:01:43.218000             3   
3    0 days 02:12:22.473000     16 0 days 00:01:41.885000             4   
4    0 days 02:14:02.152000     16 0 days 00:01:39.679000             5   
...                     ...    ...                    ...           ...   
1173 0 days 03:55:19.856000     24 0 days 00:01:22.057000            59   
1174 0 days 03:56:40.243000     24 0 days 00:01:20.387000            60   
1175 0 days 03:58:02.096000     24 0 days 00:01:21.853000            61   
1176 0 days 03:59:21.702000     24 0 days 00:01:19.606000            62   
1177 0 days 04:00:41.249000     24 0 days 00:01:19.547000            63   

      NumberOfPitStops             PitOutTime PitInTime  \
0                    0 0 days 02:04:10.602000       NaT   
1                    0                    NaT       NaT   
2                    0                    NaT       NaT   
3                    0                    NaT       NaT   
4                    0                    NaT       NaT   
...                ...                    ...       ...   
1173                 2                    NaT       NaT   
1174                 2                    NaT       NaT   
1175                 2                    NaT       NaT   
1176                 2                    NaT       NaT   
1177                 2                    NaT       NaT   

                Sector1Time            Sector2Time            Sector3Time  \
0                       NaT 0 days 00:01:01.525000 0 days 00:00:35.658000   
1    0 days 00:00:35.802000 0 days 00:01:04.157000 0 days 00:00:45.020000   
2    0 days 00:00:27.639000 0 days 00:00:47.939000 0 days 00:00:27.640000   
3    0 days 00:00:27.275000 0 days 00:00:47.325000 0 days 00:00:27.285000   
4    0 days 00:00:26.575000 0 days 00:00:46.700000 0 days 00:00:26.404000   
...                     ...                    ...                    ...   
1173 0 days 00:00:20.769000 0 days 00:00:37.659000 0 days 00:00:23.629000   
1174 0 days 00:00:22.198000 0 days 00:00:37.275000 0 days 00:00:20.914000   
1175 0 days 00:00:22.257000 0 days 00:00:38.676000 0 days 00:00:20.920000   
1176 0 days 00:00:20.998000 0 days 00:00:37.479000 0 days 00:00:21.129000   
1177 0 days 00:00:20.852000 0 days 00:00:37.685000 0 days 00:00:21.010000   

         Sector1SessionTime     Sector2SessionTime     Sector3SessionTime  \
0                       NaT 0 days 02:05:56.825000 0 days 02:06:32.478000   
1    0 days 02:07:08.227000 0 days 02:08:12.384000 0 days 02:08:57.404000   
2    0 days 02:09:25.043000 0 days 02:10:12.982000 0 days 02:10:40.622000   
3    0 days 02:11:07.897000 0 days 02:11:55.222000 0 days 02:12:22.507000   
4    0 days 02:12:49.082000 0 days 02:13:35.782000 0 days 02:14:02.186000   
...                     ...                    ...                    ...   
1173 0 days 03:54:18.581000 0 days 03:54:56.240000 0 days 03:55:19.869000   
1174 0 days 03:55:42.067000 0 days 03:56:19.342000 0 days 03:56:40.256000   
1175 0 days 03:57:02.513000 0 days 03:57:41.189000 0 days 03:58:02.109000   
1176 0 days 03:58:23.107000 0 days 03:59:00.586000 0 days 03:59:21.715000   
1177 0 days 03:59:42.567000 0 days 04:00:20.252000 0 days 04:00:41.262000   

      SpeedI1  SpeedI2  SpeedFL  SpeedST  IsPersonalBest  
0        99.0    103.0    147.0    109.0           False  
1        91.0    114.0    232.0    104.0            True  
2       137.0    130.0    229.0    233.0            True  
3       138.0    130.0    237.0    248.0            True  
4       147.0    135.0    239.0    251.0            True  
...       ...      ...      ...      ...             ...  
1173    198.0    186.0    169.0    277.0           False  
1174    191.0    186.0    259.0    280.0           False  
1175    179.0    185.0    267.0    280.0           False  
1176    194.0    187.0    267.0    282.0           False  
1177    188.0    188.0    266.0    280.0           False  

[1178 rows x 18 columns],                         Time Driver  Position GapToLeader  \
0     0 days 00:00:03.845000     16         1         NaN   
1     0 days 00:00:07.477000     16         1       LAP 1   
2     0 days 02:04:28.108000     16         2       LAP 1   
3     0 days 02:04:30.314000     16         3       LAP 1   
4     0 days 02:04:30.364000     16         1       LAP 1   
...                      ...    ...       ...         ...   
23567 0 days 04:00:27.844000     24        16         1 L   
23568 0 days 04:00:33.219000     24        16         1 L   
23569 0 days 04:00:37.605000     24        16         1 L   
23570 0 days 04:00:41.246000     24        16         1 L   
23571 0 days 04:04:22.266000     24        16          1L   

      IntervalToPositionAhead  
0                         NaN  
1                       LAP 1  
2                       LAP 1  
3                       LAP 1  
4                       LAP 1  
...                       ...  
23567                  +0.683  
23568                  +0.574  
23569                  +0.508  
23570                  +0.480  
23571                  +0.480  

[23572 rows x 5 columns], [datetime.timedelta(0), datetime.timedelta(days=1), datetime.timedelta(days=1)])


# Cell 23
/Users/nooralindeflaten/f1_ML_predictor/avrg_thr_sectors.png

#  Cell 28
### output
LapTimeSeconds  AvgSpeed  AvgThrottle  AvgBrake    AvgRPM  \
LapTimeSeconds        1.000000 -0.714838    -0.911638 -0.148008 -0.582258   
AvgSpeed             -0.714838  1.000000     0.807554  0.312882  0.905743   
AvgThrottle          -0.911638  0.807554     1.000000  0.174936  0.701165   
AvgBrake             -0.148008  0.312882     0.174936  1.000000  0.371729   
AvgRPM               -0.582258  0.905743     0.701165  0.371729  1.000000   
TyreLife             -0.471933  0.388668     0.540351  0.065280  0.278316   

                TyreLife  
LapTimeSeconds -0.471933  
AvgSpeed        0.388668  
AvgThrottle     0.540351  
AvgBrake        0.065280  
AvgRPM          0.278316  
TyreLife        1.000000  

/Users/nooralindeflaten/f1_ML_predictor/corr_matrix_drive.png

/Users/nooralindeflaten/f1_ML_predictor/pictures/Screenshot 2025-04-26 at 02.06.35.png


# 29
