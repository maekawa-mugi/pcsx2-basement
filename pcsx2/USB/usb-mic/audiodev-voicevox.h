// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Experimental, needs proper testing.
// A fake "microphone" that speaks text through a local VOICEVOX engine
// (http://127.0.0.1:50021 by default) instead of capturing real audio.
// Text is fed through a plain text file, <DataRoot>/voicevox_say.txt: every
// line appended to it is synthesized and played into the emulated mic.
// Does not use cubeb at all.

#pragma once

#include "common/Pcsx2Defs.h"
#include "audiodev.h"

class SettingsInterface;

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <vector>
#include <thread>

namespace usb_mic
{
	namespace audiodev_voicevox
	{
		static constexpr const char* DEVICE_NAME = "voicevox";

		// Queue text to be spoken by every active VOICEVOX mic. Thread safe.
		// Returns false if no VOICEVOX mic is currently running.
		bool Speak(const std::string& text);
		bool IsActive();

		// Reads [VOICEVOX] Host/Port/SpeakerId from the settings layer passed to USB device creation.
		// Must be used instead of Host::GetBase*SettingValue(), which re-locks the settings mutex
		// that is already held while USB devices are created (deadlock).
		void LoadSettings(SettingsInterface& si);

		class VoicevoxAudioDevice final : public AudioDevice
		{
		public:
			VoicevoxAudioDevice(AudioDir dir, u32 channels, s32 latency);
			~VoicevoxAudioDevice() override;

			uint32_t GetBuffer(int16_t* buff, uint32_t frames) override;
			uint32_t SetBuffer(int16_t* buff, uint32_t frames) override { return frames; }
			bool GetFrames(uint32_t* size) override;
			void SetResampling(int samplerate) override;
			bool Start() override;
			void Stop() override;

		private:
			void WorkerThread();
			bool Synthesize(const std::string& text, std::vector<int16_t>* pcm, u32* rate);
			void Enqueue(const std::vector<int16_t>& pcm, u32 src_rate);

			std::string mHost;
			u16 mPort = 50021;
			int mSpeaker = 1;
			std::string mInputPath;
			u32 mSampleRate = 48000;
			u32 mLatencyFrames = 4800;

			std::mutex mMutex;
			std::deque<int16_t> mQueue; // mono, mSampleRate
			std::chrono::steady_clock::time_point mLastTick;

			std::atomic<bool> mRun{false};
			std::thread mThread;
		};
	} // namespace audiodev_voicevox
} // namespace usb_mic
