import useSWR from "swr";
import { ValidSources } from "../types";
import { OAuthDetails } from "./credentials";
import { errorHandlingFetcher } from "../fetcher";

export async function getConnectorOauthRedirectUrl(
  connector: ValidSources,
  additional_kwargs: Record<string, string>,
  options: { adminPublic?: boolean } = {}
): Promise<string | null> {
  const queryParams = new URLSearchParams({
    desired_return_url: window.location.href,
    ...additional_kwargs,
  });
  // The backend only honors this for admins.
  if (options.adminPublic) {
    queryParams.set("admin_public", "true");
  }
  const response = await fetch(
    `/api/connector/oauth/authorize/${connector}?${queryParams.toString()}`
  );

  if (!response.ok) {
    console.error(`Failed to fetch OAuth redirect URL for ${connector}`);
    return null;
  }

  const data = await response.json();
  return data.redirect_url as string;
}

export function useOAuthDetails(sourceType: ValidSources) {
  return useSWR<OAuthDetails>(
    `/api/connector/oauth/details/${sourceType}`,
    errorHandlingFetcher,
    {
      shouldRetryOnError: false,
    }
  );
}
