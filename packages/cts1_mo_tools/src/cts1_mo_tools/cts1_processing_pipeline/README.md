# `cts1_processing_pipeline`

Every step below defaults its data-file paths (the DuckDB database, every
parquet file) from the `CTS1_DATA_DIR` environment variable (`./output` if
unset) -- see [DEPLOY.md](../../../DEPLOY.md) for running the daemon and
web UI as two containers sharing that directory.

## Steps

The numbered steps form a chain, each reading what the steps before it wrote; each one's CLI subcommand is `step_<n>`.

### Step 0: List observations.

* List every SatNOGS observation for the satellite (all statuses) into DuckDB, without downloading anything.
* Logic: query the SatNOGS API in 12-hour listing windows aligned to 00:00/12:00 UTC, each one filtered to observations starting within the window plus 25 minutes either side (so an observation right on a boundary lands in both neighbours; `raw_observations` is upserted by `id`, so the overlap costs nothing). The current window's query stops at the current time.
* Every listing attempt is logged, and a window is only listed again if it has never been listed successfully, or its latest listing started before it settled (within 2 hours of the end of its query range, when observations in it may still be in progress or uploading), or its `needs_refetch` was set to true by hand, or `--refetch-all` is passed. Re-listing a still-settling window is incremental: only observations starting from 45 minutes before its previous listing are queried, with one final full listing once it settles. So repeated runs (the daemon) only query about the last hour of observations, and an interrupted backfill picks up where it left off.
* Output: DuckDB database (`cts1_processing_pipeline.duckdb`), exported to parquet files at the end of each run.
* Output Tables:
    * `raw_observations` -- one row per SatNOGS observation.
    * `observation_listing_windows` -- one row per listing window listed so far: its latest listing (`last_listed_at`, `last_query_start_gt`/`last_query_start_lt`, `last_observation_count`), how many times it's been listed, and `needs_refetch`.
    * `observation_listing_history` -- one row per listing attempt, append-only, including failed ones (`succeeded`, `error`).

### Step 1: Download and demodulate.

* Read the observations step 0 listed from `raw_observations` (filtered to the NORAD ID and, optionally, `--start`), skipping any observation/decoder pair already recorded in `decoder_runs` -- except one whose audio download failed with anything but a 404 (usually SatNOGS being briefly unavailable), which is retried on every run until it succeeds.
* Download and demodulate each audio file.
* Download the raw data files produced by the flowgraphs (one file per frame).
* Output: the same DuckDB database as step 0, which gets checkpointed into parquet files.
* Output Tables:
    * `decoder_runs`
    * `raw_packets`

### Step 2: De-duplicate packets over time

* Read the `raw_observations` and `raw_packets` tables (from parquets) from step 1.
* Reprocess into a table with one row per packet.
* Logic: De-duplicate across decoding tools. Deduplicate across observations by when each recording says the satellite sent the packet (`transmitted_at_sat_clock` below, per recording): the same content within 10 s is one packet, so a repeat (the same chunk downlinked again 30 s later, or the same JPEG header in two images) stays separate however far apart the stations' clocks are. Decodes from recordings with no clock anchors fall back to `received_at` within 1 minute.
* `transmitted_at_sat_clock`: when the packet was transmitted, by the satellite's clock (which can be wrong: it was 32 days behind in early May 2026). Within each recording, it's interpolated over `time_in_file_ms` (askew and sso decodes only) between anchors, or extended from the nearest for packets with one on just one side. The anchors are log messages' `<time synced at>+<ms since sync>` prefixes and live beacons' timestamps plus the time those take from being stamped to being sent (390 ms basic, 430 ms extended). So a beacon's value is about 0.4 s after its own `utc_time`. Historical beacons and anchors that waited to be sent aren't used, and nothing is interpolated across the clock being set. Median over the recordings that caught the packet (the later of the middle two, never their mean); null if none had a usable anchor. See `step_2_deduplicate_packets/sat_clock.py`.
* Output: `distinct_packets_over_time.parquet`

### Step 3: Decode packets

* Read the `distinct_packets_over_time.parquet` table from step 2.
* Run the logic of the `cts1_decode_satnogs_packets` script to produce a super-wide table of all the packets.
* Output: `everything_decoded.parquet`

### Step 4: Detect satellite events from beacons

* Read the `everything_decoded.parquet` table from step 3, filtered to `BEACON_BASIC`/`BEACON_EXTENDED`/`BEACON_EXTENDED_V5PLUS` rows (all considered together, one timeline sorted by `received_at`).
* Logic: find the first beacon where an onboard counter that only ever counts up (`uptime_sec`, `eps_uptime_sec`, `duration_since_last_uplink_ms`) is lower than the previous beacon's -- that beacon is the first one received after an OBC reboot / EPS reboot / uplinked-commands event, respectively. The event's own UTC time is estimated as that beacon's `received_at` minus the counter's value.
* Output: `satellite_events_from_beacons.parquet` -- one row per detected event (unpivoted across the three event types), with `event_type`, `detected_at`, `estimated_event_at`, `time_since_event_when_detected_ms`, `obc_reboot_reason`, and `eps_reboot_reason`.

### Step 5: Reassemble telecommand responses

* Read the `everything_decoded.parquet` table from step 3, filtered to `TCMD_RESPONSE` rows. Independent of step 4 (both only depend on step 3).
* Logic: a response too long for one downlink frame is split across several packets sharing one `tcmd_ts_sent`, numbered `tcmd_response_seq_num` 1..`tcmd_response_max_seq_num`. Group packets by `tcmd_ts_sent` (plus the response code/duration/part count every part shares), order by sequence number, and join their `tcmd_response_text` back together. Any never-received part is filled with a full frame's worth (186) of `?` characters. Single-packet responses pass through as groups of one.
* Output: `reassembled_tcmd_responses.parquet` -- one row per telecommand response, with `tcmd_ts_sent`/`tcmd_sent_at`, `part_count`, `received_part_count`, `missing_seq_nums`, `is_complete`, `packet_ids`, and the reassembled `tcmd_response_text`.

### Step 6: List satellite files

* Read `reassembled_tcmd_responses.parquet` from step 5.
* Logic: every response naming a file on the satellite -- directory listings (`fs_list_directory_json`: `{"/dir/name": size, "/dir/sub/": null, ...}`), bulk downlink headers (`bulk_downlink_start*`), ADCS SD file copies (`adcs_get_latest_sd_file_blob*`, whose v2 also gives the ADCS's last-modified `datetime`, kept as `file_timestamp`), file maps (`get_file_map*`), MPI analyses (`analyze_mpi_data*`, whose `earliest` time sync is kept as `file_timestamp`), and any other response with an `action` and a `file` -- is one mention of that file. Paths are normalized to the satellite's usual form (`camera/x.img`: no leading `/`, no `//` or `./`), parsed tolerantly so a response with a lost frame (`?`-filled by step 5) still gives up everything around the gap.
* Listing quirks (firmware `LFS_list_directory_json_dict`): it takes an `offset`/`count`, with nothing in the response saying a listing is only a page -- seen in flight as listings of just the first 28 of 61 files. Since littlefs lists in name order, a listing only counts as covering the names up to its last entry (and from its first, when it has no `./` entry, i.e. a later page). Its keys echo the directory argument as typed (hence the normalization), and it isn't guaranteed to be valid JSON, so entries are matched one by one and completeness comes from step 5.
* Output: `satellite_file_mentions.parquet` -- one row per (response, file): `source`, `action`, `file_path` and `raw_path` (as given), size, whole-file SHA-256 and CRC16, `range_checksums` (JSON [start, end, kind, value]: every SHA-256/CRC16 of a byte range -- v3's `chunk_sha256`/`chunk_crc16`, a v1/v2 header's plain `sha256` when its range isn't the whole file, a whole-file CRC16 over [0, size), and a file map's `crc16_map` chunks), a header's `downlink_offset`/`downlink_length`, and a listing's directory and covered name range.
* Output: `satellite_files.parquet` -- one row per file: latest size, SHA-256 (and every one seen, plus `range_checksums_seen`: every distinct range checksum) and `file_timestamp`, sources, first/last mentioned, `path_sha256_prefix(es)` (first 3 bytes of SHA-256 of the path as a downlink command gave it -- what the v5+ beacons report), and `listing_status`: `listed`, `not_in_latest_listing` (likely deleted since), `newer_than_latest_listing` (likely created since) or `never_listed`, against the latest complete listing covering its name.

### Step 7: Reassemble downlinked files

* Read `everything_decoded.parquet` (CRC-valid `BULK_FILE_DOWNLINK` chunks, `TCMD_RESPONSE`s and `BEACON_EXTENDED_V5PLUS` beacons, live and stored) from step 3, and step 6's outputs.
* Timeline: everything is placed by when the satellite sent it, by its own clock: `transmitted_at_sat_clock` (step 2), else `received_at` moved by the median offset between the two over the 10 minutes around it; each beacon, live or stored, at its own stamp.
* Attribution: a bulk chunk carries an offset but no file name. Each chunk is tied to a file by, in order: the downlink header it fits (in the header's `offset`..`offset+length`, and sent when the downlink would have reached that offset at 780 B/s -- 3 s early to 5 s + 25% late -- by either clock; just after a new header, the previous one's last chunks still count), else the latest beacon within 2 minutes naming a file (its `bulk_downlink_file_path_sha256_prefix`, looked up in step 6's files) if the chunk's downlink could have started by then and no header came between, else the next such beacon within 2 minutes if no header comes first. Else, with no beacon around naming a file (as before the v5 beacons), the latest header vouches for chunks in its range until its downlink would have finished at 500 B/s plus 2 minutes (the same file re-sent by a telecommand whose header was missed). Else it's unattributed. But a chunk fitting two different files' headers' timing at once, or attributed any way but its own header's timing while headers for two or more files were sent within 2 minutes of it (downlinks alternating), is `ambiguous` and discarded -- unless its file only matches the satellite's SHA-256 with it (`ambiguous_verified`). Seen in flight: another image's first chunk landing in a file whose header was 0.66 s from that image's. And a chunk running past the biggest size its file was ever reported to be is unattributed (another file's).
* Downlinks: consecutive chunks of one file, with no gap over 2 minutes, no new header between them, and starting (by their offsets, at 780 B/s) within 10 s of each other.
* Consistency: before the `bulk_downlink_start_blob` fix (firmware issue #653), a new downlink didn't always close the previous file, so chunks after a header could be another file's (seen in flight). A file's downlinks are clustered by whether they agree on every overlapping byte; the cluster matching a SHA-256 the satellite reported is kept, else one not carrying another verified file's bytes, else the largest. The rest are rejected, with the reason.
* Gap filling: unattributed chunks sent within 5 minutes of one of a file's kept downlinks (and near no other file's) fill its gaps (`time_window` attribution) -- taken per unattributed downlink, nearest first, only if every chunk fits the file's size, agrees with every byte it already has, and fills at least one missing byte. Ones from across a header, or outside the byte range the file's own header was sending, are from a different downlink, so they're only taken if they complete the file with a SHA-256 the satellite reported. On the data so far: 10 more files verified, none with the wrong hash.
* Reassembly: each file's kept chunks, over every downlink of it, with `file_reassembly` (per-byte good/missing/conflicting), padded with missing bytes to the file's known size, and checked against the satellite's SHA-256s: the whole file's if any, else every reported range's (verified only if they all match and cover the file). Chunks of no named file (an unknown path's prefix, or unattributed and not used to fill a gap) are left out of both outputs.
* Output: `bulk_chunk_attributions.parquet` -- one row per bulk chunk (packet): `attribution`, `file_key`/`file_path`, `downlink_index`, its downlink's `rejected_reason`, and `in_file` (its bytes are part of its file's reassembly). Step 8 rebuilds MPI data files from it.
* Output: `file_downlink_time_periods.parquet` -- one row per time period a file was being downlinked (a new one after a gap over 2 min or a new header): file, attribution(s), start/end, chunks, offsets, bytes received, its header's fields, and `rejected_reason`.
* Output: `downlinked_files.parquet` -- one row per file: size, `file_timestamp` (UTC, by the satellite's clocks: a camera image's capture time from its `epoch_ms` header or EXIF, or an MPI recording's start from its `mpi_start` header, else step 6's, from the ADCS header or MPI analysis; null if neither, or from an unset clock), `file_metadata` (a camera image's embedded metadata JSON: capture settings, time sync, ADCS state), good/missing/conflicting byte counts, `is_complete` (every byte good -- or no byte missing and the satellite's SHA-256 matching, which settles any conflicts), `sha256` vs `expected_sha256s`/`expected_range_checksums` (`sha256_verified`; null with no hash to check, shown as "SHA-256 missing"), downlink counts, `segments` (JSON), `confirmed_ranges` (JSON [start, end, "sha256" | "crc16"] runs of downlinked bytes a satellite checksum matches: the whole file by SHA-256 once verified, else every matching range checksum, SHA-256 winning where both match -- drawn dark green (SHA-256) or teal (CRC16) on the Files page's byte coverage map), `content_kind`, an image preview where one is detected (a PiCAM image converted to JPG), the reassembled bytes (`data`), and step 6's listing/mention columns. Also has a row (without bytes) for every file step 6 knows of that was never downlinked. The web UI's Files page reads this file.

### Step 8: Extract MPI frames

* Read the `everything_decoded.parquet` table from step 3, filtered to CRC-valid `BULK_FILE_DOWNLINK` rows that look like MPI science data, and step 7's `bulk_chunk_attributions.parquet` (which file each packet is of). Runs after step 7.
* Logic: an MPI data file is a `{"mpi_start":...}` JSON header, then repeated 20480-byte blocks of raw MPI UART stream each followed by a `{"uptime_ms":...,"timestamp_ms":...}` JSON timestamp, then a `{"data_lost_bytes":...}` footer. Bulk packets carry only a file offset (no file name), so distinct chunks are grouped into same-file components: first by step 7's attribution (a chunk step 7 put into exactly one file -- `in_file` -- is that file's, and each file's chunks are one component, laid out by offset), then the rest from their content -- and a group of those linked to one file's chunks (and no other file's) joins that file. The content links: a frame straddling two chunks passing its CRC (only when the earlier chunk contributes pixel bytes, since frame counters restart at 0 every recording), or the two chunks being received seconds apart in the same observation (also bridging up to 3 never-received chunks), or non-aligned chunks agreeing on their overlap. Within a component, consecutive JSON timestamps one to three 20480-byte blocks apart (with the missing timestamps in between placed by their length and the frame counters) form an anchor span; the JSON is carved out, and every fully-received frame ending in the span is CRC-checked and its counter checked against its position. Timing: the firmware writes each timestamp after its block, usually ~100 ms late but now and then seconds late, while the MPI streams at a steady rate. So a run of 4+ consecutive timestamps is fitted with one straight line of uptime against blocks of data (Theil-Sen, robust to the late ones), and every frame in the run -- and in the blocks just beyond its ends -- is timed on it by its last byte's position (`fitted`). The fit is only used if at least half the timestamps are within 250 ms of it and none is more than 500 ms early. Spans no fit covers are linearly interpolated between their two timestamps (`interpolated`), and a block with a timestamp on only one side (e.g. where the received data runs out, or the first block of a recording) is extrapolated from that timestamp at the MPI data rate measured over all anchor spans (`extrapolated`; median per frame length/integration period). Anything not certain is dropped: unsynced (`_N`) timestamps, a time resync mid-span, a block with any CRC failure or counter/position mismatch (including a recording's first block starting with stale data from the previous one), an unfitted span whose duration is off from its recording's median (the spans after the same `mpi_start` header) by more than 10%, and any block next to such a rejected span.
* Output: `mpi_frames.parquet` -- one row per frame, with `collected_at`, `timing_method` (`fitted`, `interpolated` or `extrapolated`), `obc_uptime_ms` and `ms_since_time_sync` (both interpolated likewise), `time_sync_source`, `anchor_span_blocks`, the decoded housekeeping fields, `pixels` (JSON array), `file_path` (the file step 7 tied its chunks to; null where only the content linked them), `file_offset`, `times_received` (how many times the whole frame came down, counted in `everything_decoded` packets), `collection_started_at`/`collection_first_frame_counter` (its MPI collection, below), and `packet_ids`/`first_received_at`/`last_received_at` lineage.
* MPI collections: frames (in `collected_at` order) are grouped into collections, each identified by its first frame (time and counter). A new one starts 20 minutes after the current one's first frame, or when the frame counter drops (a new recording, or the counter wrapping around) -- unless it's by at most 64 frames between frames within 2s of each other, which is just two frames' times landing out of order.
* Logs a table of what became of every distinct CRC-valid frame received: how many were kept (fitted/interpolated/extrapolated), and how many were lost, for each reason.

### Step 9: Clean MPI frames

* Read `mpi_frames.parquet` from step 8. Only depends on step 8.
* Logic: the MPI cleaning from simple_sat_ops' MPI viewer (`utils/mpi_viewer.c`), in three steps, each building on the one before -- see `step_9_clean_mpi_frames/cleaning.py`. Step 1 undoes the instrument's own background subtraction (which uses a 0 V frame kept every 256 frames, landing frames on a ~2000 DN offset), leaving raw counts. Step 2 detrends each frame by taking off a least-squares line through its first two and last two pixels. Step 3 takes off a local background: the pixel-by-pixel median of the 0 V first frames of the 5 sweeps centred on each sweep. Steps 2 and 3 put the 2000 DN offset back on. Each frame collection is cleaned on its own, and the whole file is recomputed every run, since a frame's cleaned values depend on its neighbours.
* Night reference: the viewer's alternative cleaning (its `k` key), alongside the three steps -- see `step_9_clean_mpi_frames/night_reference.py`. The inner dome doesn't sweep in flight, so steps 2 and 3 take a steady ion signal off with the background. This puts a background measured in the dark in their place, one per integration period (260 and 1000; pixels 48-112 only), fitted every run on the frames of 12 fixed time windows in past night recordings. It needs those recordings in `mpi_frames.parquet`: without any for a period, that period's frames are null.
* Fixed calibration: the night reference's cleaning against a stored background (`step_9_clean_mpi_frames/fixed_calibration.json`) rather than one fitted each run, so each recording is cleaned from its own frames alone -- see `step_9_clean_mpi_frames/fixed_calibration.py`. The background is an instrument constant (each dark recording's own fit agrees with the pooled one to 1-17 DN RMS, against a ~5000 DN pattern), so with the same recordings in the input this matches the night reference. Refit it by hand when more dark recordings come down: `python -m cts1_mo_tools.cts1_processing_pipeline.step_9_clean_mpi_frames.fixed_calibration [DATA_DIR]`.
* Raw, levels restored: raw counts with only the instrument's re-zeroing taken out -- see `step_9_clean_mpi_frames/levels_restored.py`. Step 1's undo, then each 256-frame range's whole-strip level is matched to the one before it (the estimate frames read a nearly uniform 80-200 DN off their neighbours, so step 1 alone still steps at each). No background is subtracted and only the recording itself is used. Null for a recording with no background estimate.
* Output: `mpi_frames_cleaned.parquet` -- `mpi_frames.parquet`'s rows and columns, plus `pixels_clean_step_1`, `pixels_clean_step_2`, `pixels_clean_step_3`, `pixels_clean_night_reference`, `pixels_clean_fixed_calibration` and `pixels_raw_levels_restored` (JSON arrays on the same pixel indices as `pixels`; null where a frame has no value at that step), and `moment_levels_restored_minus_median`, `moment_night_reference` and `moment_fixed_calibration` (each frame's signal centroid, as a pixel index, on those cleanings; null with no signal) with each one's `signal_strength_*` (its total DN above the baseline, to tell a real moment from noise). The web UI's MPI Vis page reads this file.

### Step 10: Summarize MPI collections

* Read `mpi_frames.parquet` from step 8, and (if present) `everything_decoded.parquet` from step 3, `reassembled_tcmd_responses.parquet` from step 5 and `tle_history.parquet` from source step 1. Depends on all four.
* Collection summary: each collection's start/end, frames present vs expected from the counters, largest gap, integration period(s), time sync source(s) and age, the file(s) on the satellite its frames were downlinked from (`file_paths`, by step 8's `file_path`), and MPI board temperature range, from its frames (in `mpi_frames.parquet`).
* Orbit: each collection's start and end are SGP4-propagated (satkit) from the TLE published right before each time (a backward `join_asof` on the TLE epochs -- see `orbit.py`) for the sub-satellite latitude/longitude, and its lighting is sampled every second in between: sunlit `yes` (full sunlight throughout), `no` (Earth's umbra throughout), or `partly`.
* MPI analyses: the satellite's own summary of an MPI data file, from a complete, successful `analyze_mpi_data_*` telecommand response (step 5's output, parsed as JSON) -- each file's primary analysis is the latest version (the `v<N>` in its `action`), then the largest, then the earliest received. A frame collection overlapping an analysis's `earliest`..`latest` (give or take 60s) is merged into it -- unless the frames' `file_path`s and the analysis's `file` are both known and differ (two recordings a minute apart overlap each other's analysis), and the merged collection's start/end become the analysis's `earliest`/`latest`. An analysis with no frames downlinked is still a collection.
* Beacons: each collection's beacons are those whose onboard timestamp (`unix_epoch_time_ms`, the source of `utc_time`) falls within its start/end (the MPI data's own timestamps) give or take 10 s, each beacon counted once however often it was received. From them: how many (all, and extended), the ADCS estimation and control modes, each attitude angle's range (the smallest arc, so yaw through ±180 isn't a 360° swing), the largest swing and body rate, the worst ADCS pointing error, a slew flag (a swing of 10° or more, or a rate over 1 °/s), the OBC oscillator (MHz), and the time since the last time sync and its source(s). Only extended beacons carry the ADCS and clock fields. See `step_10_summarize_mpi_collections/beacons.py`.
* Strong signals: for each strong signal in an analysis, how many frames starting in its `bytes` range were downlinked (and recovered) during the analysis's `earliest`..`latest`.
* Output: `mpi_analyses.parquet` -- every distinct successful `analyze_mpi_data_*` response (identical re-downlinks kept once), one row each: the `analysis_*` fields below plus the raw `analysis_response_text`, and `analysis_strong_signal_frames_downlinked` (JSON array: for each strong signal, how many frames starting in its `bytes` range were downlinked and recovered during the analysis's `earliest`..`latest`).
* Output: `mpi_collections.parquet` -- one row per data collection event

### Step 11: Detect TX outages

* Read `raw_observations.parquet`, `raw_packets.parquet` and `decoder_runs.parquet` from step 1, and `everything_decoded.parquet` from step 3.
* Logic: a station is "reliable" if at least 60% of its 50+ decoded observations got a good packet (`rs_correctable` and `csp_crc_valid`; Laplace-smoothed). An observation only counts as decoded if an audio decoder ran on it without an error -- not `satnogs_client_live_data` alone, which succeeds even when the audio couldn't be downloaded. A gap of 3h+ between consecutive good packets (from any station), or since the latest one (up to the end of the latest decoded observation), is a TX outage if reliable stations' observations wholly inside it all missed, from at least 2 different stations. Hit rates are then re-estimated without the outages' observations, and the outages found again. `probability_by_chance` is the product of the missed observations' station miss rates (assumes independent misses, so it's a rough guide). See `step_11_detect_tx_outages/pipeline.py`.
* Output: `tx_outages.parquet` -- one row per outage, newest first: `last_good_packet_at`, `last_uncorrectable_packet_at` (latest packet failing Reed-Solomon after the last good one and before the first missed pass; null if none), `first_good_packet_after_at` (null while `is_ongoing`), `gap_duration_ms`, `missed_observation_count`/`missed_station_count`/`missed_stations` (`name (#station id)`)/`missed_observation_ids`, `probability_by_chance`, and the first beacon within 1h of recovery (`recovery_beacon_at`, `recovery_obc_uptime_sec`, `recovery_eps_uptime_sec`, `recovery_obc_reboot_reason`, `recovery_eps_reboot_reason`; null while ongoing). The web UI's Satellite Events page shows it.

## Source steps

Each fetches outside data some numbered step or the web UI reads, and doesn't depend on any other step. The daemon runs them at the start of each run, before the numbered steps; each one's CLI subcommand is `source_step_<n>`.

### Source step 1: Fetch TLE history

* Download every TLE Space-Track has published for the satellite from the [`juliensimon/space-track-tle-history`](https://huggingface.co/datasets/juliensimon/space-track-tle-history) Hugging Face dataset (DuckDB reading its parquet files over `hf://`). Doesn't depend on any other step.
* Refetched at most every 6 hours (the dataset updates about daily, and the query takes tens of seconds). A failed fetch keeps the previous file and only logs a warning.
* Output: `tle_history.parquet` -- one row per TLE: `norad_id`, `epoch` (UTC), and the orbital elements (`inclination`, `raan`, `eccentricity`, `arg_perigee`, `mean_anomaly`, `mean_motion`, `mean_motion_dot`, `bstar`), plus `intl_designator` and `altitude_km`.

### Source step 2: Fetch SatNOGS schedule

* Fetch every SatNOGS observation of the satellite scheduled over the next 3 days (status `future`). Doesn't depend on any other step.
* Refetched at most every 30 minutes. A failed fetch keeps the previous file and only logs a warning.
* Output: `satnogs_schedule.parquet` -- one row per scheduled observation: `observation_id`, `ground_station_id`, `start`, `end` (UTC), and `fetched_at`. For planning downlinks for when stations are listening.

### Source step 3: Archive geomagnetic forecasts

* Fetch GFZ Potsdam's latest ensemble forecasts of Kp, Hp30 and Hp60 (the next 3 days), and append each run that differs from the last one archived for its index. Doesn't depend on any other step. A failed fetch skips that index and only logs a warning.
* GFZ's files carry no issue time, so `fetched_at` (first fetch of the run) stands in for it, late by up to one daemon interval.
* Output: `geomag_forecasts.parquet` -- one row per forecast interval per run: `index`, `fetched_at`, `time` (interval start, UTC), and the ensemble's `minimum`, `median`, `maximum`. The web UI's Space Weather page scores it against the observed indices (`score_forecasts`: error of the median, bias, and how often the observed value fell within the min-max range, by lead time).

## Running

### Parquet steps

* `cts1_processing_pipeline parquet_steps` runs every parquet-in-parquet-out step (2-11) once, in order -- e.g. to regenerate their outputs after changing one of them.
* Unlike the daemon, it doesn't list, download or fetch anything (steps 0 and 1, and the source steps), and runs once rather than continuously. Step 10 uses whatever `tle_history.parquet` is already in `--data-dir`.

### Partitioned outputs and incremental runs

* `raw_packets.parquet`, `distinct_packets_over_time.parquet` and `everything_decoded.parquet` are directories holding one file per UTC day of `received_at` (e.g. `everything_decoded.parquet/2026-11-05.parquet`). Polars reads such a directory just like a single file (`pl.scan_parquet(path)`). Never put any other file in one: polars then refuses to read it. See `partitions.py`.
* Every partition file of a directory has the same schema. For `everything_decoded`, that's `step_3_decode_packets/schema.py`'s `DECODED_SCHEMA`: when the decoder grows a field, add it there (a test checks this).
* Step 1 only re-exports partitions whose row count in DuckDB changed. Steps 2 and 3 run either in full or incrementally (`incremental=True`), reprocessing only what's affected by the partitions of their input that changed since their last run, as recorded in `<output>.state.json` next to their output. An incremental run's output is the same as a full run's.
* The daemon's first run after it starts is always in full (so a new deploy reprocesses everything); every run after that is incremental, and picks up history landed by idle backfill too. Deleting an output directory (or its `.state.json`) forces a full rebuild of it on the next run.

### Daemon

* Runs every step continuously instead of one-off: an initial backfill of `--start` (default: 24h), then a rerun of every step every `--interval` minutes (default: 15). Each run is the source steps, then steps 0-11 in order.
* `--start` is resolved to an absolute time once, at startup, and every run covers the same span: step 0 only re-lists the tail of the listing windows that haven't settled yet (about the last hour of observations), and step 1 only decodes observations not already recorded in `decoder_runs`. So a SatNOGS observation that was still uploading during one run is picked up by the next.
* With `--idle-backfill` (or `CTS1_IDLE_BACKFILL=1`), the time between runs is spent backfilling steps 0 and 1 for the history before `--start`, back to the satellite's first observations: one 12h listing window at a time, newest first, picking only windows step 0 hasn't listed or with observations step 1 hasn't decoded. A trigger request or the next scheduled run is honoured between windows. Steps 2 onwards pick up the backfilled packets on the next run.
* Runs until interrupted (Ctrl+C).

### Web UI

* Read any/all of the above parquet files/tables.
* Serve a multi-user, web-based UI for exploring packets, exporting files, etc.
