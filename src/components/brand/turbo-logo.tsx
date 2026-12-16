import { HStack } from "@astryxdesign/core/HStack";
import { Text } from "@astryxdesign/core/Text";

export function TurboLogo({ size = "md" }: { size?: "sm" | "md" }) {
  const iconSize = size === "sm" ? 22 : 26;

  return (
    <HStack gap={2} vAlign="center" className="shrink-0 whitespace-nowrap">
      <svg
        width={iconSize}
        height={iconSize}
        viewBox="0 0 28 28"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          x="1"
          y="1"
          width="26"
          height="26"
          rx="7"
          fill="#1D1A1A"
          stroke="#3E3634"
          strokeWidth="1.25"
        />
        <path
          d="M7.5 9.5H16.5L13.5 14H20.5L11.5 21L13.5 15.5H7.5L10.5 9.5Z"
          fill="#F03603"
        />
        <rect x="18" y="8" width="3" height="3" rx="0.75" fill="#FFFFFF" />
      </svg>

      <Text
        weight="semibold"
        size={size === "sm" ? "base" : "lg"}
        className="tracking-[-0.03em] text-[color:var(--color-text-primary)] whitespace-nowrap"
      >
        TurboLLM
      </Text>
    </HStack>
  );
}
