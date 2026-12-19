#ifndef QUENCH_SPEECH_CHAT_H
#define QUENCH_SPEECH_CHAT_H
#import <Foundation/Foundation.h>
#include <stdatomic.h>

#define SPEECH_GEMMA @"gemma-4-12B-it-4bit"
#define SPEECH_QWEN @"Qwen4-35B-A3B-abliterated-oQ4-mtp"

// Exact catalog membership matters because the server may otherwise
// silently route an unknown model ID to the currently loaded model.
BOOL speech_registered(NSString *model);
NSString *speech_chat(NSString *model, NSArray *messages, BOOL thinking,
                      _Atomic bool *cancel);

@interface SpeechConversation : NSObject
- (instancetype)initWithInstruction:(NSString *)instruction;
- (NSArray *)messagesFor:(NSString *)heard;
- (void)remember:(NSString *)heard answer:(NSString *)answer;
@end

#endif
