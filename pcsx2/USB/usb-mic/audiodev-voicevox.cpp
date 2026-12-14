// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Experimental, needs proper testing.

#include "USB/usb-mic/audiodev-voicevox.h"
#include "Host.h"
#include "common/SettingsInterface.h"
#include "Config.h"
#include "common/Console.h"
#include "common/Path.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string_view>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t BAD_SOCK = INVALID_SOCKET;
static void CloseSock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t BAD_SOCK = -1;
static void CloseSock(sock_t s) { close(s); }
#endif

namespace
{
	std::string UrlEncode(const std::string& s)
	{
		static const char hex[] = "0123456789ABCDEF";
		std::string out;
		for (unsigned char c : s)
		{
			if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-' || c == '_' || c == '.' || c == '~')
				out += static_cast<char>(c);
			else
			{
				out += '%';
				out += hex[c >> 4];
				out += hex[c & 15];
			}
		}
		return out;
	}

	// Minimal blocking HTTP/1.1 POST (Connection: close). Returns status code or -1.
	int HttpPost(const std::string& host, u16 port, const std::string& path, const std::string& body,
		std::vector<uint8_t>* out)
	{
#ifdef _WIN32
		static bool wsa_ok = [] {
			WSADATA d;
			return WSAStartup(MAKEWORD(2, 2), &d) == 0;
		}();
		if (!wsa_ok)
			return -1;
#endif
		addrinfo hints = {};
		hints.ai_family = AF_UNSPEC;
		hints.ai_socktype = SOCK_STREAM;
		addrinfo* res = nullptr;
		if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res)
			return -1;

		sock_t s = BAD_SOCK;
		for (addrinfo* ai = res; ai; ai = ai->ai_next)
		{
			s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
			if (s == BAD_SOCK)
				continue;
			if (connect(s, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0)
				break;
			CloseSock(s);
			s = BAD_SOCK;
		}
		freeaddrinfo(res);
		if (s == BAD_SOCK)
			return -1;

#ifdef _WIN32
		DWORD tmo = 30000;
		setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tmo), sizeof(tmo));
#else
		timeval tmo = {30, 0};
		setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tmo, sizeof(tmo));
#endif

		std::string req = "POST " + path + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) +
		                  "\r\nContent-Type: application/json\r\nAccept: */*\r\nConnection: close\r\nContent-Length: " +
		                  std::to_string(body.size()) + "\r\n\r\n" + body;
		size_t sent = 0;
		while (sent < req.size())
		{
			const int n = send(s, req.data() + sent, static_cast<int>(req.size() - sent), 0);
			if (n <= 0)
			{
				CloseSock(s);
				return -1;
			}
			sent += static_cast<size_t>(n);
		}

		std::vector<uint8_t> raw;
		char buf[16384];
		for (;;)
		{
			const int n = recv(s, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			raw.insert(raw.end(), buf, buf + n);
		}
		CloseSock(s);

		const std::string_view sv(reinterpret_cast<const char*>(raw.data()), raw.size());
		const size_t hdr_end = sv.find("\r\n\r\n");
		if (hdr_end == std::string_view::npos || sv.size() < 12)
			return -1;
		const int status = std::atoi(std::string(sv.substr(9, 3)).c_str());

		std::string hdr(sv.substr(0, hdr_end));
		std::transform(hdr.begin(), hdr.end(), hdr.begin(), [](unsigned char c) { return std::tolower(c); });
		const bool chunked = hdr.find("transfer-encoding: chunked") != std::string::npos;

		out->clear();
		size_t pos = hdr_end + 4;
		if (!chunked)
		{
			out->assign(raw.begin() + pos, raw.end());
		}
		else
		{
			while (pos < raw.size())
			{
				const size_t eol = sv.find("\r\n", pos);
				if (eol == std::string_view::npos)
					break;
				const size_t len = std::strtoul(std::string(sv.substr(pos, eol - pos)).c_str(), nullptr, 16);
				pos = eol + 2;
				if (len == 0 || pos + len > raw.size())
					break;
				out->insert(out->end(), raw.begin() + pos, raw.begin() + pos + len);
				pos += len + 2;
			}
		}
		return status;
	}

	u32 Rd32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<u32>(p[3]) << 24); }
	u32 Rd16(const uint8_t* p) { return p[0] | (p[1] << 8); }
} // namespace

namespace usb_mic
{
	namespace audiodev_voicevox
	{
		static std::mutex s_pending_mutex;
		static std::deque<std::string> s_pending;
		static std::atomic<int> s_active{0};

		bool Speak(const std::string& text)
		{
			if (s_active.load() == 0 || text.empty())
				return false;
			std::lock_guard<std::mutex> lk(s_pending_mutex);
			s_pending.push_back(text);
			return true;
		}

		bool IsActive() { return s_active.load() > 0; }

		static std::mutex s_cfg_mutex;
		static std::string s_cfg_host = "127.0.0.1";
		static int s_cfg_port = 50021;
		static int s_cfg_speaker = 1;

		void LoadSettings(SettingsInterface& si)
		{
			std::lock_guard<std::mutex> lk(s_cfg_mutex);
			s_cfg_host = si.GetStringValue("VOICEVOX", "Host", "127.0.0.1");
			s_cfg_port = si.GetIntValue("VOICEVOX", "Port", 50021);
			s_cfg_speaker = si.GetIntValue("VOICEVOX", "SpeakerId", 1);
		}

		VoicevoxAudioDevice::VoicevoxAudioDevice(AudioDir dir, u32 channels, s32 latency)
			: AudioDevice(dir, channels)
		{
			// Settings live in PCSX2.ini: [VOICEVOX] Host, Port, SpeakerId
			{
				std::lock_guard<std::mutex> lk(s_cfg_mutex);
				mHost = s_cfg_host;
				mPort = static_cast<u16>(s_cfg_port);
				mSpeaker = s_cfg_speaker;
			}
			mInputPath = Path::Combine(EmuFolders::DataRoot, "voicevox_say.txt");
			mLatencyFrames = (mSampleRate * (std::max)(latency, 1)) / 1000u;
			mLastTick = std::chrono::steady_clock::now();
		}

		VoicevoxAudioDevice::~VoicevoxAudioDevice()
		{
			Stop();
		}

		bool VoicevoxAudioDevice::Start()
		{
			if (mRun.exchange(true))
				return true;
			{
				std::lock_guard<std::mutex> lk(mMutex);
				mQueue.clear();
				mLastTick = std::chrono::steady_clock::now();
			}
			s_active++;
			mThread = std::thread(&VoicevoxAudioDevice::WorkerThread, this);
			Console.WriteLn("(audiodev_voicevox) Write text lines to '%s' to speak via VOICEVOX at %s:%u (speaker %d)",
				mInputPath.c_str(), mHost.c_str(), mPort, mSpeaker);
			return true;
		}

		void VoicevoxAudioDevice::Stop()
		{
			if (!mRun.exchange(false))
				return;
			if (mThread.joinable())
				mThread.join();
			s_active--;
		}

		void VoicevoxAudioDevice::SetResampling(int samplerate)
		{
			std::lock_guard<std::mutex> lk(mMutex);
			if (samplerate <= 0)
				return;
			mLatencyFrames = (mLatencyFrames * static_cast<u32>(samplerate)) / mSampleRate;
			mSampleRate = static_cast<u32>(samplerate);
			mQueue.clear();
		}

		bool VoicevoxAudioDevice::GetFrames(uint32_t* size)
		{
			std::lock_guard<std::mutex> lk(mMutex);
			// Behave like a real capture stream: silence keeps flowing in real time
			// when no speech is queued, otherwise the mic would NAK forever.
			const auto now = std::chrono::steady_clock::now();
			const double sec = std::chrono::duration<double>(now - mLastTick).count();
			mLastTick = now;
			const u32 due = (std::min<u32>)(static_cast<u32>(sec * mSampleRate), mLatencyFrames);
			// Only pad silence when speech is not currently pending.
			if (mQueue.size() < due)
				mQueue.insert(mQueue.end(), due - mQueue.size(), 0);
			*size = static_cast<uint32_t>(mQueue.size());
			return true;
		}

		uint32_t VoicevoxAudioDevice::GetBuffer(int16_t* buff, uint32_t frames)
		{
			std::lock_guard<std::mutex> lk(mMutex);
			const u32 n = (std::min<u32>)(frames, static_cast<u32>(mQueue.size()));
			const u32 ch = GetChannels();
			for (u32 i = 0; i < n; i++)
			{
				const int16_t v = mQueue.front();
				mQueue.pop_front();
				for (u32 c = 0; c < ch; c++)
					buff[i * ch + c] = v;
			}
			return n;
		}

		void VoicevoxAudioDevice::Enqueue(const std::vector<int16_t>& pcm, u32 src_rate)
		{
			std::lock_guard<std::mutex> lk(mMutex);
			if (pcm.empty() || src_rate == 0)
				return;
			// Linear resample to the rate the emulated mic asked for.
			const u64 out_n = static_cast<u64>(pcm.size()) * mSampleRate / src_rate;
			for (u64 i = 0; i < out_n; i++)
			{
				const double p = static_cast<double>(i) * src_rate / mSampleRate;
				const size_t i0 = static_cast<size_t>(p);
				const size_t i1 = (std::min)(i0 + 1, pcm.size() - 1);
				const double f = p - i0;
				mQueue.push_back(static_cast<int16_t>(pcm[i0] * (1.0 - f) + pcm[i1] * f));
			}
			// Short trailing silence so the game's recognizer sees an utterance end.
			mQueue.insert(mQueue.end(), mSampleRate / 2, 0);
		}

		bool VoicevoxAudioDevice::Synthesize(const std::string& text, std::vector<int16_t>* pcm, u32* rate)
		{
			std::vector<uint8_t> body;
			const std::string spk = std::to_string(mSpeaker);

			int st = HttpPost(mHost, mPort, "/audio_query?speaker=" + spk + "&text=" + UrlEncode(text), std::string(), &body);
			if (st != 200)
			{
				Console.Error("(audiodev_voicevox) audio_query failed (status %d). Is the VOICEVOX engine running?", st);
				return false;
			}
			const std::string query(body.begin(), body.end());

			st = HttpPost(mHost, mPort, "/synthesis?speaker=" + spk, query, &body);
			if (st != 200 || body.size() < 44)
			{
				Console.Error("(audiodev_voicevox) synthesis failed (status %d)", st);
				return false;
			}

			// Parse RIFF/WAVE: expect 16-bit PCM.
			const uint8_t* d = body.data();
			if (std::memcmp(d, "RIFF", 4) != 0 || std::memcmp(d + 8, "WAVE", 4) != 0)
				return false;
			u32 ch = 1, bits = 16;
			*rate = 24000;
			size_t p = 12;
			while (p + 8 <= body.size())
			{
				const u32 len = Rd32(d + p + 4);
				if (std::memcmp(d + p, "fmt ", 4) == 0 && p + 8 + 16 <= body.size())
				{
					ch = Rd16(d + p + 10);
					*rate = Rd32(d + p + 12);
					bits = Rd16(d + p + 22);
				}
				else if (std::memcmp(d + p, "data", 4) == 0)
				{
					const size_t avail = (std::min<size_t>)(len, body.size() - p - 8);
					if (bits != 16 || ch == 0)
						return false;
					const size_t frames = avail / (2 * ch);
					pcm->resize(frames);
					for (size_t i = 0; i < frames; i++) // take first channel
						(*pcm)[i] = static_cast<int16_t>(Rd16(d + p + 8 + i * 2 * ch));
					return true;
				}
				p += 8 + len + (len & 1);
			}
			return false;
		}

		void VoicevoxAudioDevice::WorkerThread()
		{
			while (mRun.load())
			{
				std::this_thread::sleep_for(std::chrono::milliseconds(200));

				std::string text;
				{
					std::lock_guard<std::mutex> lk(s_pending_mutex);
					// With several mics only one worker needs to win each line; first come first served.
					while (!s_pending.empty())
					{
						text += s_pending.front();
						text += '\n';
						s_pending.pop_front();
					}
				}
				if (text.empty())
				{
					std::error_code ec;
					const auto path = std::filesystem::path(reinterpret_cast<const char8_t*>(mInputPath.c_str()));
					if (!std::filesystem::exists(path, ec) || std::filesystem::file_size(path, ec) == 0)
						continue;
					{
						std::ifstream in(path, std::ios::binary);
						std::stringstream ss;
						ss << in.rdbuf();
						text = ss.str();
					}
					std::ofstream(path, std::ios::binary | std::ios::trunc); // consume
				}

				std::istringstream lines(text);
				std::string line;
				while (mRun.load() && std::getline(lines, line))
				{
					while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
						line.pop_back();
					if (line.size() >= 3 && line.compare(0, 3, "\xEF\xBB\xBF") == 0)
						line.erase(0, 3); // UTF-8 BOM
					if (line.empty())
						continue;

					std::vector<int16_t> pcm;
					u32 rate = 24000;
					if (Synthesize(line, &pcm, &rate))
						Enqueue(pcm, rate);
				}
			}
		}
	} // namespace audiodev_voicevox
} // namespace usb_mic
